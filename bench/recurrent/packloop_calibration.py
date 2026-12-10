"""Offline PackLoop attention costs. No CUDA, I/O or model work at lookup time."""
from bisect import bisect_left
from collections import Counter
from itertools import product
from math import isfinite


SCHEMA = "packloop-sglang-extend-attention-v1"
LAYOUT_SCHEMA = "packloop-sglang-layout-attention-v2"
LAYOUTS = ("packed", "split")


def _axis(values, label):
    axis = tuple(values)
    if (not axis or any(type(n) is not int or n < 1 for n in axis)
            or axis != tuple(sorted(set(axis)))):
        raise ValueError(f"{label} must be strictly increasing positive integers")
    return axis


def _segment(points, value):
    i = bisect_left(points, value)
    if i < len(points) and points[i] == value:
        return points[i], points[i], 0.0
    if i == 0 or i == len(points):
        raise ValueError(f"PackLoop calibration cannot extrapolate {value} outside {points}")
    lo, hi = points[i - 1], points[i]
    return lo, hi, (value - lo) / (hi - lo)


def calibration_rows(sizes, contexts, widths, depth, draft_depth, block, measure):
    """Replay each distinct attention layout once and retain its component times.

    ``measure(N, context, first_loop, end_loop, row_width)`` returns seconds.
    The paper's first shallow loop is generalized to d shallow loops for
    diagnostics with d > 1; those are not the paper's Ouro calibration.
    """
    sizes, contexts, widths = (
        _axis(values, label) for values, label in
        ((sizes, "Batches"), (contexts, "Contexts"), (widths, "Widths"))
    )
    if not 1 <= draft_depth < depth or block < 1:
        raise ValueError("Invalid PackLoop calibration depths or block")
    rows = []
    for batch, context in product(sizes, contexts):
        wide = measure(batch, context, draft_depth, depth, block)
        for width in widths:
            all_loops = measure(batch, context, 0, depth, width)
            shallow = measure(batch, context, 0, draft_depth, width)
            try:
                _costs(all_loops, shallow, wide)
            except ValueError as exc:
                raise ValueError(
                    f"{exc} (B={batch}, context={context}, width={width}, "
                    f"all={all_loops:.7g}s, shallow={shallow:.7g}s, deep={wide:.7g}s)"
                ) from exc
            rows.append(dict(batch=batch, context=context, width=width, all_seconds=all_loops,
                             shallow_seconds=shallow, wide_seconds=wide))
    return rows


def _costs(all_loops, shallow, wide):
    if (any(not isfinite(x) or x <= 0 for x in (all_loops, shallow, wide))
            or all_loops <= shallow):
        raise ValueError("PackLoop timings must be positive and all-loops must exceed shallow-only; recalibrate")
    return all_loops - shallow, wide


class AttentionCosts:
    """Immutable lookup for one model, GPU, engine and EOQ configuration.

    For ragged batches, evaluate the same-size homogeneous curve at each live
    context and average. This is an approximation, not a ragged GPU measurement.
    """

    def __init__(self, artifact, *, identity, depth, draft_depth, block):
        if (artifact["schema"], artifact["identity"], artifact["depth"], artifact["draft_depth"],
                artifact["block"]) != (SCHEMA, identity, depth, draft_depth, block):
            raise ValueError("PackLoop calibration does not match this engine or schedule")
        self.batches = _axis(artifact["batches"], "Batches")
        self.contexts = _axis(artifact["contexts"], "Contexts")
        self.widths = _axis(artifact["widths"], "Widths")
        grid = {}
        wide_by_point = {}
        for row in artifact["rows"]:
            key = row["batch"], row["context"], row["width"]
            if any(type(n) is not int for n in key) or key in grid:
                raise ValueError("Invalid or duplicate PackLoop calibration point")
            costs = _costs(row["all_seconds"], row["shallow_seconds"], row["wide_seconds"])
            if wide_by_point.setdefault(key[:2], costs[1]) != costs[1]:
                raise ValueError("Wide block cost varies across shallow widths at the same calibration point")
            grid[key] = costs
        if grid.keys() != set(product(self.batches, self.contexts, self.widths)):
            raise ValueError("PackLoop calibration must contain a complete batch/context/width grid")
        self._grid = grid

    def require_coverage(self, batch, min_context, max_context, widths):
        """Require coverage as a fixed batch drains and its prompts grow."""
        for n in (1, batch):
            _segment(self.batches, n)
        for context in (min_context, max_context):
            _segment(self.contexts, context)
        if not set(widths) <= set(self.widths):
            raise ValueError("PackLoop shallow widths were not calibrated")

    def __call__(self, contexts: tuple[int, ...], width: int) -> tuple[float, float]:
        if type(width) is not int or width not in self.widths:
            raise ValueError("PackLoop shallow width was not calibrated")
        lo_n, hi_n, w_n = _segment(self.batches, len(contexts))
        total_n = total_w = 0.0
        for context, count in Counter(contexts).items():
            lo_l, hi_l, w_l = _segment(self.contexts, context)
            for b, b_weight in ((lo_n, 1 - w_n), (hi_n, w_n)):
                for length, weight in ((lo_l, 1 - w_l), (hi_l, w_l)):
                    if b_weight and weight:
                        fn, fw = self._grid[b, length, width]
                        total_n += fn * count * b_weight * weight
                        total_w += fw * count * b_weight * weight
        return total_n / len(contexts), total_w / len(contexts)


def layout_costs(artifact, *, identity, depth, draft_depth, block, require_measured_layouts):
    options = dict(identity=identity, depth=depth, draft_depth=draft_depth, block=block)
    if artifact.get("schema") == LAYOUT_SCHEMA:
        if artifact["rows_by_layout"].keys() != set(LAYOUTS):
            raise ValueError("PackLoop calibration requires both packed and split layout grids")
        return {layout: AttentionCosts(dict(artifact, schema=SCHEMA, rows=artifact["rows_by_layout"][layout]),
                                       **options) for layout in LAYOUTS}
    if require_measured_layouts:
        raise ValueError("Frozen A800 cells require separately measured packed and split calibrations")
    legacy = AttentionCosts(artifact, **options)
    return dict.fromkeys(LAYOUTS, legacy)
