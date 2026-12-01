"""Plan four-bank synthetic PackLoop calibration inputs for both Huginn panels."""
import argparse
from dataclasses import dataclass
from pathlib import Path

from bench.common import digest, write_json
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, sha256_file
from bench.recurrent.sglang_compact_kv import layer_kv_bytes
from scripts.plan_huginn_ragged_calibration import read_frozen_batches

BATCH = 64
DRAFT_DEPTHS = (4, 8)
WIDTHS = (3, 8)
WIDTH = max(WIDTHS)


def _midpoints(low, high):
    if low > high:
        raise ValueError("Empty synthetic calibration interval")
    return sorted({low, (low + high) // 2, high})


def _balanced_contexts(count, total, peak, floor):
    """Keep one exact longest row and spread the rest, without padding physical KV."""
    if count == 1:
        if peak != total:
            raise ValueError("Single-row calibration requires total == peak")
        return (peak,)
    short, remainder = divmod(total - peak, count - 1)
    rows = (short,) * (count - 1 - remainder) + (short + 1,) * remainder + (peak,)
    if sum(rows) != total or not floor <= rows[0] <= rows[-2] <= peak:
        raise ValueError("Impossible calibration row geometry")
    return rows


def _occupancy_shapes(panel, samples, active, budget):
    if panel == "historical":
        prompts = [row[0] for row in samples]
        progress = [(n,) * active for n in _midpoints(0, budget)]
        progress.append(tuple(i * budget // max(1, active - 1) for i in range(active)))
        shapes = set()
        for prompt in _midpoints(min(prompts), max(prompts)):
            for generated in progress:
                shapes.add((prompt, tuple(prompt + n for n in generated)))
        return sorted(shapes)
    if panel != "independent":
        raise ValueError("Unknown Huginn calibration panel")
    lo_sum = min(sum(row[:active]) for row in samples)
    hi_sum = max(sum(row[-active:]) for row in samples) + active * budget
    floor = min(row[0] for row in samples)
    lo_peak = min(row[active - 1] for row in samples)
    hi_peak = max(row[-1] for row in samples) + budget
    shapes = set()
    for total in _midpoints(lo_sum, hi_sum):
        peaks = _midpoints(max(lo_peak, (total + active - 1) // active),
                           min(hi_peak, total - (active - 1) * floor))
        for peak in peaks:
            shapes.add((0, _balanced_contexts(active, total, peak, floor)))
    return sorted(shapes)


def _slots(shared_prompt, contexts, width):
    return shared_prompt + sum(context - shared_prompt + width for context in contexts)


def _kv_bytes(slots):
    """Size the four distinct recurrent banks and four idle non-recurrent layers."""
    return layer_kv_bytes((slots * HUGINN_DEPTH,) * 4 + (1,) * 4,
                          heads=55, key_dim=96, value_dim=96, element_bytes=2)


@dataclass(frozen=True)
class SyntheticShape:
    contexts: tuple[int, ...]
    shared_prompt_length: int

    def paths(self, capacity, loop, width, *, reserve_width=WIDTH):
        """Place this shape in a fixed arena; only immutable prefix addresses may alias."""
        if (not self.contexts or min(self.contexts) < 1
                or not 1 <= width <= reserve_width or not 0 <= loop < HUGINN_DEPTH
                or not 0 <= self.shared_prompt_length <= min(self.contexts)
                or _slots(self.shared_prompt_length, self.contexts, reserve_width) > capacity):
            raise ValueError("Calibration shape outside the fixed four-bank arena")
        offset = loop * capacity
        shared = tuple(range(offset + 1, offset + self.shared_prompt_length + 1))
        cursor = offset + len(shared) + 1
        for context in self.contexts:
            first_write = cursor + context - len(shared)
            yield shared + tuple(range(cursor, first_write)), tuple(range(first_write, first_write + width))
            cursor = first_write + reserve_width


def panel_grid(panel, cases, *, batch, decode_positions, width):
    if (type(batch) is not int or batch < 1 or type(decode_positions) is not int or decode_positions < 0
            or type(width) is not int or width < 1):
        raise ValueError("Invalid calibration dimensions")
    samples = [tuple(sorted(row)) for row in cases]
    if not samples or any(len(row) != batch or any(type(n) is not int or n < 1 for n in row) for row in samples):
        raise ValueError("Calibration needs nonempty full batches of positive prompt lengths")
    shared = panel == "historical"
    if shared and any(row[0] != row[-1] for row in samples):
        raise ValueError("Historical calibration expects a single duplicated prompt per batch")
    capacity = max(_slots(row[0] if shared else 0, tuple(n + decode_positions for n in row), width)
                   for row in samples)
    grid = []
    for active in range(1, batch + 1):
        for shared_prompt, contexts in _occupancy_shapes(panel, samples, active, decode_positions):
            slots = _slots(shared_prompt, contexts, width)
            if slots > capacity:
                raise ValueError("Synthetic calibration exceeded the panel's exact KV slot envelope")
            paths = tuple(SyntheticShape(contexts, shared_prompt).paths(
                capacity, HUGINN_DEPTH - 1, width, reserve_width=width,
            ))
            grid.append(dict(active=active, contexts=contexts, shared_prompt_length=shared_prompt,
                             logical_slots=slots, last_loop_paths_sha256=digest(paths)))
    if max(point["logical_slots"] for point in grid) != capacity:
        raise ValueError("Synthetic calibration missed the panel's largest working set")
    return dict(logical_slots=capacity, kv_bytes=_kv_bytes(capacity), shape_count=len(grid),
                min_context=min(row[0] for row in samples),
                max_context=max(row[-1] for row in samples) + decode_positions, grid=grid)


def build_plan(assets, reference):
    config, checkpoint, reference_sha, panels = read_frozen_batches(assets, reference, BATCH)
    result = {
        panel: panel_grid(panel, [[len(records[key][0]) for key in case] for case in cases],
                          batch=BATCH, decode_positions=config["tokens"] - 1, width=WIDTH)
        for panel, cases, records in panels
    }
    return dict(kind="huginn_packloop_synthetic_four_bank_grid", status="plan",
                diagnostic_only=True, matrix_sha256=sha256_file(CONFIG),
                checkpoint_sha256=checkpoint, independent_reference_sha256=reference_sha,
                batch=BATCH, depth=HUGINN_DEPTH, draft_depths=DRAFT_DEPTHS, widths=WIDTHS,
                tokens=config["tokens"], panels=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new PackLoop calibration plan path")
    write_json(args.output, build_plan(args.assets, args.reference))


if __name__ == "__main__":
    main()
