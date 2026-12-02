"""Candidate cost surface for memory-bounded Huginn calibration, not a timing input."""
from argparse import ArgumentParser
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from pathlib import Path

from bench.common import digest, project_path, write_json
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, sha256_file
from scripts.plan_huginn_packloop_grid import BATCH, WIDTH, SyntheticShape, panel_grid
from scripts.plan_huginn_ragged_calibration import read_frozen_batches, read_single_pass_batches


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


def build_envelope_plan(assets, reference=None, *, cohort=None, mixed64_plan=None):
    holdout = None
    if reference is not None and cohort is None and mixed64_plan is None:
        config, checkpoint, reference_sha, panels = read_frozen_batches(assets, reference, BATCH)
        sources = dict(independent_reference_sha256=reference_sha)
    elif reference is None and cohort is not None and mixed64_plan is not None:
        from scripts.plan_huginn_packloop_holdout import build_holdout_plan

        config, checkpoint, panels = read_single_pass_batches(assets, cohort, BATCH, mixed64_plan=mixed64_plan)
        holdout = build_holdout_plan(assets, cohort=cohort, mixed64_plan=mixed64_plan)
        sources = dict(mixed64_plan_sha256=mixed64_plan[1], holdout_plan_digest=digest(holdout),
                       timing_slots_sha256={panel: digest(cases) for panel, cases, _ in panels})
    else:
        raise ValueError("Use the archived reference or the frozen cohort and mixed-batch plan")
    result = {}
    for panel, cases, records in panels:
        prompts = [[len(records[key][0]) for key in case] for case in cases]
        budget = config["tokens"] - 1
        domain = CostSurface(panel, prompts, budget)
        archived = panel_grid(panel, prompts, batch=BATCH, decode_positions=budget, width=WIDTH)
        if holdout is None:
            source_indices = {(p["shared_prompt_length"], tuple(p["contexts"])): i
                              for i, p in enumerate(archived["grid"])}
        else:
            source_indices = {(p["shared_prompt_length"], tuple(p["contexts"])): i
                              for i, p in enumerate(holdout["panels"][panel]["points"]) if p["role"] == "anchor"}
        capacity = archived["logical_slots"]
        points = []
        for key, shape in domain.points():
            prefix, contexts = shape.shared_prompt_length, shape.contexts
            last_bank = tuple(shape.paths(capacity, HUGINN_DEPTH - 1, WIDTH))
            path_sha = digest(last_bank)
            source = source_indices.get((prefix, contexts))
            if holdout is not None and source is not None:
                point = holdout["panels"][panel]["points"][source]
                if tuple(point["key"]) != key or point["last_loop_paths_sha256"] != path_sha:
                    raise ValueError("Holdout anchors use a different four-bank arena")
            points.append(dict(key=key, contexts=contexts, shared_prompt_length=prefix, active=len(contexts),
                               last_loop_paths_sha256=path_sha, reusable_grid_index=source))
        result[panel] = dict(logical_slots=capacity, kv_bytes=archived["kv_bytes"], points=points,
                             reusable_points=sum(p["reusable_grid_index"] is not None for p in points))
        grid_hash = "archived_panel_sha256" if holdout is None else "synthetic_grid_sha256"
        result[panel][grid_hash] = digest(archived)
    return dict(kind="huginn_packloop_cost_surface_plan", schema_version=1, diagnostic_only=True,
                matrix_sha256=sha256_file(CONFIG), checkpoint_sha256=checkpoint,
                panels=result, **sources)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reference", type=Path)
    inputs.add_argument("--single-pass-cohort", type=Path)
    parser.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new cost surface plan path")
    try:
        plan = build_envelope_plan(args.assets, args.reference, cohort=args.single_pass_cohort,
                                   mixed64_plan=args.mixed64_plan)
    except ValueError as error:
        parser.error(str(error))
    write_json(args.output, plan)


if __name__ == "__main__":
    main()
