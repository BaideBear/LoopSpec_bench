"""Ragged PackLoop attention costs over the frozen Huginn B=64 inputs."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite

from bench.common import digest

from .matrix import HUGINN_DEPTH
from .packloop_calibration import LAYOUTS


RAGGED_AUDIT = "huginn-b64-attention-surface-audit-v1"
RAGGED_BATCH = 64
DRAFTS = (4, 8)
WIDTHS = (3, 8)
WIDTH = max(WIDTHS)
APPROXIMATE_COSTS = "nearest_measured_shape_v1"


def ragged_slots(shared_prompt, contexts, width):
    return shared_prompt + sum(context - shared_prompt + width for context in contexts)


@dataclass(frozen=True)
class SyntheticShape:
    contexts: tuple[int, ...]
    shared_prompt_length: int

    def paths(self, capacity, loop, width, *, reserve_width=WIDTH):
        """Place this shape in a fixed arena; only immutable prefix addresses may alias."""
        if (not self.contexts or min(self.contexts) < 1
                or not 1 <= width <= reserve_width or not 0 <= loop < HUGINN_DEPTH
                or not 0 <= self.shared_prompt_length <= min(self.contexts)
                or ragged_slots(self.shared_prompt_length, self.contexts, reserve_width) > capacity):
            raise ValueError("Calibration shape outside the fixed four-bank arena")
        offset = loop * capacity
        shared = tuple(range(offset + 1, offset + self.shared_prompt_length + 1))
        cursor = offset + len(shared) + 1
        for context in self.contexts:
            first_write = cursor + context - len(shared)
            yield shared + tuple(range(cursor, first_write)), tuple(range(first_write, first_write + width))
            cursor = first_write + reserve_width


def _knots(lo, hi):
    if lo > hi:
        raise ValueError("Empty calibration interval")
    return tuple(sorted({lo, (lo + hi) // 2, hi}))


def _weights(axis, value):
    i = bisect_left(axis, value)
    if i < len(axis) and axis[i] == value:
        return ((axis[i], 1),)
    if i == 0 or i == len(axis):
        raise ValueError(f"Calibration cannot extrapolate {value} outside {axis}")
    lo, hi = axis[i - 1 : i + 1]
    upper = (value - lo) / (hi - lo)
    return (lo, 1 - upper), (hi, upper)


@dataclass(frozen=True)
class Envelope:
    active: int
    low_total: int
    high_total: int
    low_peak: int
    high_peak: int
    row_floor: int

    def peak_bounds(self, total):
        if not self.low_total <= total <= self.high_total:
            raise ValueError("Live token total falls outside calibrated bounds")
        n = self.active
        return (max(self.low_peak, (total + n - 1) // n),
                min(self.high_peak, total - (n - 1) * self.row_floor))

    def shape(self, total, peak):
        n = self.active
        if n == 1:
            return (peak,)
        short, remainder = divmod(total - peak, n - 1)
        return (short,) * (n - 1 - remainder) + (short + 1,) * remainder + (peak,)

    def coordinates(self, total, peak):
        lo, hi = self.peak_bounds(total)
        if not lo <= peak <= hi:
            raise ValueError("Longest row falls outside calibrated bounds for its token total")
        return Fraction(peak - lo, hi - lo) if hi != lo else Fraction(0)


class CostSurface:
    """Interpolate only inside measured slices at the same active request count.

    The coordinate for the longest row is its position within the feasible
    interval at that total, not its absolute length. This avoids extrapolating
    across the sloped total/peak boundary near the smallest and largest shapes.
    """

    def __init__(self, panel, prompts, budget):
        prompts = tuple(tuple(sorted(row)) for row in prompts)
        if (panel not in ("historical", "independent") or not prompts or not prompts[0]
                or type(budget) is not int or budget < 0 or any(
                    len(row) != len(prompts[0]) or any(type(x) is not int or x < 1 for x in row)
                    for row in prompts)):
            raise ValueError("Expected full batches of positive prompt lengths and a decode budget")
        self.panel = panel
        self.batch = len(prompts[0])
        if panel == "historical":
            if any(row[0] != row[-1] for row in prompts):
                raise ValueError("A historical batch must have one shared prompt")
            self.prefixes = _knots(min(row[0] for row in prompts), max(row[0] for row in prompts))
            self.envelopes = {n: Envelope(n, 0, n * budget, 0, budget, 0)
                              for n in range(1, self.batch + 1)}
        else:
            self.prefixes = (0,)
            floor = min(row[0] for row in prompts)
            peak = max(row[-1] for row in prompts) + budget
            self.envelopes = {
                n: Envelope(n, min(sum(row[:n]) for row in prompts),
                            max(sum(row[-n:]) for row in prompts) + n * budget,
                            min(row[n - 1] for row in prompts), peak, floor)
                for n in range(1, self.batch + 1)
            }

    def points(self):
        for prefix in self.prefixes:
            for n, envelope in self.envelopes.items():
                for total in _knots(envelope.low_total, envelope.high_total):
                    for peak in _knots(*envelope.peak_bounds(total)):
                        shape = SyntheticShape(tuple(prefix + x for x in envelope.shape(total, peak)), prefix)
                        yield (prefix, n, total, peak), shape

    def weights(self, contexts, shared_prompt_length):
        n = len(contexts)
        if (n not in self.envelopes or type(shared_prompt_length) is not int
                or any(type(x) is not int or x < 1 for x in contexts)):
            raise ValueError("Invalid live batch geometry")
        prefixes = _weights(self.prefixes, shared_prompt_length)
        envelope = self.envelopes[n]
        progress = tuple(x - shared_prompt_length for x in contexts)
        if min(progress) < envelope.row_floor:
            raise ValueError("Live row falls below the calibrated floor")
        total, peak = sum(progress), max(progress)
        relative = envelope.coordinates(total, peak)
        for base, w_base in prefixes:
            for anchor, w_sum in _weights(_knots(envelope.low_total, envelope.high_total), total):
                lo, hi = envelope.peak_bounds(anchor)
                peaks = _knots(lo, hi)
                # Degenerate slices have no peak axis. Their single sample is
                # the limiting endpoint as the feasible interval collapses.
                if lo == hi:
                    peak_weights = ((lo, 1),)
                else:
                    normalized = tuple(Fraction(x - lo, hi - lo) for x in peaks)
                    peak_values = dict(zip(normalized, peaks, strict=True))
                    peak_weights = tuple((peak_values[p], w) for p, w in _weights(normalized, relative))
                for anchor_peak, w_peak in peak_weights:
                    yield (base, n, anchor, anchor_peak), w_base * w_sum * w_peak

    def bind(self, costs):
        """Bind one layout/width's measured (F_n, F_w) pairs to all required points."""
        if costs.keys() != {key for key, _ in self.points()}:
            raise ValueError("Candidate calibration must cover all required shape knots")
        costs = {k: tuple(v) for k, v in costs.items()}
        if any(len(cost) != 2 or any(not isfinite(x) or x <= 0 for x in cost) for cost in costs.values()):
            raise ValueError("Expected finite, positive measured attention costs")

        def lookup(contexts, shared_prompt_length):
            mix = tuple(self.weights(contexts, shared_prompt_length))
            return tuple(fsum(costs[key][i] * w for key, w in mix) for i in (0, 1))

        return lookup


class RaggedAttentionCosts:
    def __init__(self, domain, by_width, *, sharing):
        self.lookups = {width: domain.bind(values) for width, values in by_width.items()}
        self.sharing = sharing

    def for_requests(self, requests):
        prefix = 0
        if self.sharing:
            prompt = requests[0].prompt
            if any(request.prompt != prompt for request in requests[1:]):
                raise ValueError("Historical ragged costs require one shared, immutable prompt")
            prefix = len(prompt)

        def lookup(contexts, width):
            return self.lookups[width](contexts, prefix)

        return lookup


def ragged_cost_provenance(artifact, identity):
    source_gpu, runtime_gpu = artifact["identity"]["gpu_uuid"], identity["gpu_uuid"]
    estimated = len(artifact["missing_indices"])
    if estimated or source_gpu != runtime_gpu:
        return dict(estimation=APPROXIMATE_COSTS if estimated else None,
                    measured_points=artifact["verified_points"], estimated_points=estimated,
                    source_gpu_uuid=source_gpu, runtime_gpu_uuid=runtime_gpu)
    return None


def _nearest_measured(domain, present, absent):
    """Choose a measured point in normalized prefix, occupancy and decode coordinates."""
    prefix_span = max(1, domain.prefixes[-1] - domain.prefixes[0])

    def features(key):
        prefix, active, total, peak = key
        envelope = domain.envelopes[active]
        return ((prefix - domain.prefixes[0]) / prefix_span, active / domain.batch,
                (total - envelope.low_total) / max(1, envelope.high_total - envelope.low_total),
                (peak - envelope.low_peak) / max(1, envelope.high_peak - envelope.low_peak))

    measured = [(key, features(key)) for key in present]
    substitutes = {}
    for key in absent:
        p, n, t, m = features(key)
        substitutes[key] = min(measured, key=lambda row: (
            abs(p - row[1][0]) + abs(n - row[1][1]) + abs(t - row[1][2]) + abs(m - row[1][3])
        ))[0]
    return substitutes


def load_ragged_costs(artifact, *, identity, draft, workload, slots, records, tokens, plan_sha, shared_prompt_kv,
                      allow_approximation=False):
    """Bind measured costs and, when requested, estimate gaps without changing the source audit."""
    sharing = workload == "historical"
    if (identity.get("model") != "huginn-3.5b" or identity.get("kv_layout") != "huginn_role_compact"
            or not identity.get("native_packloop_sha256") or draft not in DRAFTS or not plan_sha
            or workload not in ("historical", "independent") or shared_prompt_kv is not sharing
            or not slots or any(len(batch) != RAGGED_BATCH for batch in slots)):
        raise ValueError("Ragged calibration requires compact native Huginn B=64 and the frozen mixed64 workload")
    missing = artifact.get("missing_indices")
    source = artifact.get("identity", {})
    if ((artifact.get("kind"), artifact.get("panel"), artifact.get("mixed64_plan_sha256"),
         artifact.get("slots_sha256")) != (RAGGED_AUDIT, workload, plan_sha, digest(slots))
            or not isinstance(missing, list) or any(type(i) is not int for i in missing)
            or artifact.get("status") != ("partial" if missing else "complete")
            or (missing and (not allow_approximation or not sharing))
            or (source != identity and (
                not allow_approximation or not source.get("gpu_uuid") or not identity.get("gpu_uuid")
                or source.get("gpu") != "NVIDIA A800-SXM4-80GB"
                or (source | {"gpu_uuid": identity["gpu_uuid"]}) != identity
            ))
            or not artifact.get("holdout_errors")):
        raise ValueError("Ragged calibration is incomplete or belongs to different inputs or hardware")
    if sharing and any(any(records[k][0] != records[batch[0]][0] for k in batch[1:]) for batch in slots):
        raise ValueError("Historical timed batches must share one identical prompt")
    prompts = [tuple(len(records[k][0]) for k in batch) for batch in slots]
    domain = CostSurface(workload, prompts, tokens - 1)
    points = [key for key, _ in domain.points()]
    rows = artifact["points"]
    if (missing != sorted(set(missing)) or any(not 0 <= i < len(points) for i in missing)
            or not rows or (artifact.get("expected_points"), artifact.get("verified_points"), len(rows))
            != (len(points), len(points) - len(missing), len(points) - len(missing))):
        raise ValueError("Ragged calibration does not account for every live batch shape")
    missing_set = set(missing)
    measured = [key for i, key in enumerate(points) if i not in missing_set]
    substitutions = _nearest_measured(domain, measured, [points[i] for i in missing]) if missing else {}
    configs = {(layout, d, width) for layout in LAYOUTS for d in DRAFTS for width in WIDTHS}
    costs = {layout: {width: {} for width in WIDTHS} for layout in LAYOUTS}
    for key, point in zip(measured, rows, strict=True):
        coords = point["key"]
        if tuple(coords) != key or any(type(n) is not int for n in coords):
            raise ValueError("Ragged calibration changed the frozen shape coordinates")
        deltas = point["cost_deltas"]
        values = {(row["layout"], row["draft"], row["width"]): (row["overflow_seconds"], row["wide_seconds"])
                  for row in deltas}
        if len(deltas) != len(configs) or values.keys() != configs or any(
            type(t) not in (int, float) or not isfinite(t) or t <= 0 for pair in values.values() for t in pair
        ):
            raise ValueError("Ragged calibration needs positive measured costs for both layouts and depths")
        if any(len({values[layout, d, width][1] for width in WIDTHS}) != 1 for layout in LAYOUTS for d in DRAFTS):
            raise ValueError("Ragged wide-block costs must share the measured block across shallow widths")
        for layout, widths in costs.items():
            for width, table in widths.items():
                table[key] = values[layout, draft, width]
    for widths in costs.values():
        for table in widths.values():
            table.update((key, table[measured_key]) for key, measured_key in substitutions.items())
    return {layout: RaggedAttentionCosts(domain, widths, sharing=sharing) for layout, widths in costs.items()}
