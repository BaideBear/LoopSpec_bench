"""Position-coupled full-vocabulary sampling for shared AR and LoopFill."""
from dataclasses import dataclass
from hashlib import sha256
from struct import pack


SAMPLING_PROTOCOL = "sha256-position-u24-inverse-cdf-fp32-v1"


@dataclass(frozen=True, slots=True)
class SampleDraw:
    temperature: float
    uniform: float


@dataclass(frozen=True, slots=True)
class PositionSampling:
    temperature: float
    seed: int
    stream_id: str

    def __post_init__(self):
        if not 2.0**-126 <= self.temperature <= (2.0 - 2.0**-23) * 2.0**127:
            raise ValueError("Sampling temperature must be a positive finite normal FP32 value")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64 or not self.stream_id:
            raise ValueError("Sampling requires a uint64 seed and a stable stream ID")

    def draw(self, index: int) -> SampleDraw:
        if not 0 <= index < 2**64:
            raise ValueError("Invalid sampling output index")
        key = b"LoopFill position v1\0" + pack(">QQ", self.seed, index) + self.stream_id.encode("utf-8")
        u24 = int.from_bytes(sha256(key).digest()[:3], "big")
        return SampleDraw(self.temperature, u24 / 2**24)


def select_tokens(logits, draws, *, intervals=None):
    """Return [rows, 1] token IDs; only explicitly sampled rows materialize a CDF."""
    import torch

    choices = logits.argmax(dim=-1, keepdim=True)
    rows, temperatures, uniforms = [], [], []
    for i, draw in enumerate(draws):
        if draw is not None:
            rows.append(i)
            temperatures.append(draw.temperature)
            uniforms.append(draw.uniform)
    if rows:
        indices = torch.tensor(rows, dtype=torch.long, device=logits.device)
        temperature, uniform = torch.tensor((temperatures, uniforms), device=logits.device, dtype=torch.float32)
        scores = logits.index_select(0, indices).float()
        scores = (scores - scores.amax(dim=-1, keepdim=True)) / temperature[:, None]
        cdf = scores.exp().cumsum(dim=-1)
        total = cdf[:, -1:]
        # Search half-open intervals [F(token-1), F(token)); rounding
        # near 1 must not select an empty interval or pass the end.
        target = torch.minimum(total * uniform[:, None], torch.nextafter(total, torch.zeros_like(total)))
        sample = torch.searchsorted(cdf, target, right=True)
        choices.index_copy_(0, indices, sample)
        if intervals is not None:
            lower = cdf.gather(1, (sample - 1).clamp_min(0)).masked_fill(sample == 0, 0)
            upper = cdf.gather(1, sample)
            bounds = torch.cat((target, lower, upper, total), dim=1).tolist()
            for row, temp, u, token, (cut, low, high, mass) in zip(
                rows, temperatures, uniforms, sample.flatten().tolist(), bounds, strict=True,
            ):
                intervals[row] = dict(temperature=temp, uniform=u, token=token, target_mass=cut,
                                      lower_mass=low, upper_mass=high, total_mass=mass)
    return choices
