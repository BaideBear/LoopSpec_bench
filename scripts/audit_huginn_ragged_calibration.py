"""Verify frozen Huginn B=64 bank-control receipts without running CUDA."""
import argparse
import json
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import median
from uuid import UUID

from bench.common import digest, read_json
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, sha256_file
from bench.recurrent.sglang_compact_kv import layer_kv_bytes
from scripts.audit_shared_a800 import A800
from scripts.plan_huginn_ragged_calibration import progress_shapes, ragged_plan, read_frozen_batches, tail_progress_shapes


BATCH, WIDTHS, DRAFTS = 64, (3, 8), (4, 8)
ARMS = {"four_bank": [0, 1, 2, 3], "two_bank": [0, 1, 0, 1]}
LAYOUTS = ("packed", "split")
PROGRESS = ("start", "midpoint", "skewed", "last")
FINAL_KIND = "huginn_ragged_kv_bank_control"
PROGRESS_KIND = "huginn_ragged_progress_kv_bank_control"
TAIL_KIND = "huginn_ragged_tail_kv_bank_control"
SHAPES = {(0, HUGINN_DEPTH, w) for w in WIDTHS} | {
    (0, d, w) for d, w in product(DRAFTS, WIDTHS)
} | {(d, HUGINN_DEPTH, max(WIDTHS)) for d in DRAFTS}


def verify_plan(plan, *, tokens, checkpoint, reference_sha, panels, probe_sha):
    kind = plan["kind"]
    requested = plan.get("progress_shapes", ())
    active_counts = plan.get("active_counts", ())
    if (
        kind not in (FINAL_KIND, PROGRESS_KIND, TAIL_KIND)
        or (plan["status"], plan["diagnostic_only"], plan["batch"], plan["arms"]) != ("plan", True, BATCH, ARMS)
        or (kind != FINAL_KIND and (not isinstance(requested, list) or not requested
            or any(name not in PROGRESS for name in requested) or len(set(requested)) != len(requested)))
        or (kind == FINAL_KIND and ("progress_shapes" in plan or "arena_max_context" in plan))
        or (kind == TAIL_KIND and (not isinstance(active_counts, list) or not active_counts
            or any(type(n) is not int or not 2 <= n < BATCH for n in active_counts)
            or len(set(active_counts)) != len(active_counts)))
        or (kind != TAIL_KIND and "active_counts" in plan)
        or plan["gpu"] not in (4, 5, 6, 7)
        or (plan["checkpoint_sha256"], plan["reference_sha256"], plan["probe_sha256"])
        != (checkpoint, reference_sha, probe_sha)
        or any(type(plan[k]) is not int or plan[k] < minimum
               for k, minimum in (("repeats", 2), ("graph_replays", 1), ("seed", 0)))
        or not plan["cases"]
    ):
        raise ValueError("Plan differs from the frozen workload or probe")
    frozen = {f"{panel}/{case[0]}": (panel, case, records)
              for panel, cases, records in panels for case in cases}
    expected_by_case, seen = {}, set()
    for row in plan["cases"]:
        label = row["case"]
        if label not in frozen:
            raise ValueError("Unknown frozen case")
        if label not in expected_by_case:
            panel, case, records = frozen[label]
            if len(case) != BATCH:
                raise ValueError("Plan changed the full-batch shape")
            prompts = [tuple(records[key][0]) for key in case]
            lengths = list(map(len, prompts))
            share = panel == "historical"
            logical_slots = sum(map(len, set(prompts) if share else prompts))
            logical_slots += BATCH * (tokens - 1 + max(WIDTHS))
            final = dict(case=label, case_sha256=digest(case), prompt_lengths=lengths, shared_identical_prompts=share,
                         logical_slots=logical_slots, max_context=max(lengths) + tokens - 1)
            if requested:
                if active_counts:
                    base = ragged_plan(prompts, tokens - 1, max(WIDTHS), share_identical_prompts=share)
                    shapes = (shape for n in active_counts for _, shape in tail_progress_shapes(base, max(WIDTHS), n))
                else:
                    shapes = progress_shapes(prompts, tokens - 1, max(WIDTHS), share_identical_prompts=share)
                expected_by_case[label] = {
                    (shape["shape"], shape.get("active_requests")):
                        dict(final, progress=shape, max_context=max(shape["contexts"]), arena_max_context=final["max_context"])
                    for shape in shapes if shape["shape"] in requested
                }
            else:
                expected_by_case[label] = {(None, None): final}
        shape = row.get("progress", {})
        name = shape.get("shape"), shape.get("active_requests")
        key = label, name
        if key in seen:
            raise ValueError("Duplicate frozen case and progress shape")
        if row != expected_by_case[label].get(name):
            raise ValueError("Plan changed the full-batch shape or its KV allocation")
        seen.add(key)
    if seen != {(label, name) for label, shapes in expected_by_case.items() for name in shapes}:
        raise ValueError("Missing planned progress shapes for a frozen case")
    if requested and (
        plan["arena_max_context"] != max(row["arena_max_context"] for row in plan["cases"])
    ):
        raise ValueError("Plan has inconsistent reserved context")
    capacity = max(row["logical_slots"] for row in plan["cases"])
    kv_bytes = layer_kv_bytes((HUGINN_DEPTH * capacity,) * 4 + (1,) * 4,
                              heads=55, key_dim=96, value_dim=96, element_bytes=2)
    if (plan["capacity"], plan["max_context"], plan["mapping_rows"], plan["kv_bytes"]) != (
        capacity, max(row["max_context"] for row in plan["cases"]), BATCH * HUGINN_DEPTH * max(WIDTHS),
        kv_bytes,
    ):
        raise ValueError("Plan has inconsistent memory or row geometry")


def decision_interval(boundaries, *, lower_inclusive):
    """Where the two cost estimates disagree with the other scheduler state held fixed."""
    lowest = min(boundaries, key=boundaries.get)
    highest = max(boundaries, key=boundaries.get)
    lo, hi = boundaries[lowest], boundaries[highest]
    if lo == hi:
        return None
    return dict(lower=lo, upper=hi, lower_inclusive=lower_inclusive,
                upper_inclusive=not lower_inclusive, early_arm=lowest)


def separated_interval(measured, interpolated, *, lower_inclusive):
    """Report disagreement only where all repeats on each side give the same decision."""
    if measured[1] < interpolated[0]:
        edges = dict(measured=measured[1], interpolated=interpolated[0])
    elif interpolated[1] < measured[0]:
        edges = dict(measured=measured[0], interpolated=interpolated[1])
    else:
        return None
    return decision_interval(edges, lower_inclusive=lower_inclusive)


def check_layout(data, repeats, *, include_decision_intervals=False):
    if data["attention_output_bit_equal"] is not True:
        raise ValueError("The probe did not record equal attention outputs")
    actual = {}
    for row in data["seconds"]:
        shape = tuple(row[k] for k in ("first", "end", "width"))
        if (any(type(n) is not int for n in shape) or shape in actual or shape not in SHAPES
                or len(row["pairs"]) != repeats):
            raise ValueError("Unexpected shape or incomplete timing repeats")
        for i, pair in enumerate(row["pairs"]):
            order = list(ARMS) if i % 2 == 0 else list(reversed(ARMS))
            if (set(pair) != ARMS.keys() | {"order"} or pair["order"] != order
                    or any(type(pair[arm]) not in (float, int) or not isfinite(pair[arm]) or pair[arm] <= 0 for arm in ARMS)):
                raise ValueError("Invalid or non-alternating paired times")
        actual[shape] = row["pairs"]
    if actual.keys() != SHAPES:
        raise ValueError("Incomplete timing shapes")
    components, decisions = [], []
    for draft, width in product(DRAFTS, WIDTHS):
        ratios, intervals = [], []
        for full, shallow, deep in zip(
            actual[0, HUGINN_DEPTH, width], actual[0, draft, width], actual[draft, HUGINN_DEPTH, max(WIDTHS)], strict=True
        ):
            two = full["two_bank"] - shallow["two_bank"]
            four = full["four_bank"] - shallow["four_bank"]
            if min(two, four) <= 0:
                raise ValueError("Full attention time did not exceed shallow attention time")
            fn, fw = two / four, deep["two_bank"] / deep["four_bank"]
            if not (isfinite(fn) and isfinite(fw) and fn > 0 and fw > 0):
                raise ValueError("Nonfinite or underflowed cost ratio")
            ratios.append(dict(fn_two_over_four=fn, fw_two_over_four=fw, eoq_two_over_four=sqrt(fw)))
            if include_decision_intervals:
                # Pipeline is tau > F_n/.4; the EOQ backlog test is
                # backlog * sqrt(kappa*tau/(2*arrival)) >= sqrt(F_w).
                cutoff = dict(two_bank=two / 0.4, four_bank=four / 0.4)
                if not all(map(isfinite, cutoff.values())):
                    raise ValueError("Nonfinite pipeline cutoff")
                intervals.append(dict(
                    pipeline_pass_seconds=decision_interval(cutoff, lower_inclusive=False),
                    eoq_normalized_backlog=decision_interval(
                        {arm: sqrt(deep[arm]) for arm in ARMS}, lower_inclusive=True),
                ))
        summary = {k: median(row[k] for row in ratios) for k in ratios[0]}
        components.append(dict(draft=draft, width=width, ratios=ratios, medians=summary))
        if include_decision_intervals:
            decisions.append(dict(draft=draft, width=width, paired_intervals=intervals))
    if components != data["component_ratios"]:
        raise ValueError("Reported cost ratios differ from recomputed paired timings")
    result = {"paired_shapes": len(actual), "timing_pairs": len(actual) * repeats}
    if include_decision_intervals:
        result["decision_intervals"] = decisions
    return result


def verify_report(plan, report, gpu_uuid, *, include_decision_intervals=False):
    stable = plan.keys() - {"status", "cases"}
    if (report["status"] != "ok" or any(report[k] != plan[k] for k in stable)
            or set(report) != plan.keys() | {"identity", "peak_allocated_bytes"}
            or len(report["cases"]) != len(plan["cases"])):
        raise ValueError("Completed diagnostic does not match its pinned plan")
    identity = report["identity"]
    if any(identity.get(key) != value for key, value in dict(
        model="huginn-3.5b", model_manifest_sha256=plan["checkpoint_sha256"], gpu=A800,
        gpu_uuid=str(UUID(gpu_uuid.removeprefix("GPU-"))), dtype="torch.bfloat16", deterministic=True,
        attention_backend="triton", kv_layout="huginn_role_compact", page_size=1,
    ).items()) or not identity.get("native_packloop_sha256"):
        raise ValueError("Probe used a different physical GPU or attention engine")
    if type(report["peak_allocated_bytes"]) is not int or report["peak_allocated_bytes"] < plan["kv_bytes"]:
        raise ValueError("Reported peak allocation is smaller than the four-bank KV pool")
    cases = []
    for expected, case in zip(plan["cases"], report["cases"], strict=True):
        layouts = case["layouts"]
        if {k: v for k, v in case.items() if k != "layouts"} != expected or layouts.keys() != set(LAYOUTS):
            raise ValueError("Report changed the frozen geometry or omitted a layout")
        checked = dict(case=case["case"], layouts={
            k: check_layout(layouts[k], plan["repeats"], include_decision_intervals=include_decision_intervals)
            for k in LAYOUTS
        })
        if "progress" in case:
            checked.update(progress=case["progress"]["shape"], route_sha256=case["progress"]["route_sha256"])
            if "active_requests" in case["progress"]:
                checked["active_requests"] = case["progress"]["active_requests"]
        cases.append(checked)
    return cases


def tail_holdout(report):
    """Compare interpolation against measured interior points in one audited tail report."""
    if report["kind"] != TAIL_KIND or report["status"] != "ok" or len(report["active_counts"]) < 3:
        raise ValueError("Occupancy holdout needs a finished tail report with at least three measured counts")
    points = sorted(report["active_counts"])
    groups = {}
    for case in report["cases"]:
        shape = case["progress"]
        groups.setdefault((case["case"], shape["shape"]), {})[shape["active_requests"]] = case["layouts"]

    def components(layout, draft, width, bank):
        values = {(row["first"], row["end"], row["width"]): [pair[bank] for pair in row["pairs"]]
                  for row in layout["seconds"]}
        full, shallow = values[0, HUGINN_DEPTH, width], values[0, draft, width]
        return ([a - b for a, b in zip(full, shallow, strict=True)], values[draft, HUGINN_DEPTH, max(WIDTHS)])

    rows = []
    for (case, progress), by_count in groups.items():
        for layout, (lo, n, hi), draft, width, bank in product(
            LAYOUTS, zip(points, points[1:], points[2:]), DRAFTS, WIDTHS, ARMS,
        ):
            lower, held, upper = (components(by_count[k][layout], draft, width, bank) for k in (lo, n, hi))
            weight = (n - lo) / (hi - lo)
            actual = tuple(map(median, held))
            estimate = tuple((1 - weight) * median(a) + weight * median(b) for a, b in zip(lower, upper, strict=True))
            errors = tuple(abs(a / b - 1) for a, b in zip(estimate, actual, strict=True))
            # The occupancies are measured separately. Bound every combination of anchor repeats.
            actual_ranges = tuple((min(v), max(v)) for v in held)
            estimate_ranges = tuple(
                ((1 - weight) * min(a) + weight * min(b), (1 - weight) * max(a) + weight * max(b))
                for a, b in zip(lower, upper, strict=True)
            )
            pipeline_ranges = [tuple(v / .4 for v in bounds) for bounds in (actual_ranges[0], estimate_ranges[0])]
            eoq_ranges = [tuple(map(sqrt, bounds)) for bounds in (actual_ranges[1], estimate_ranges[1])]
            if not all(isfinite(value) for value in (*estimate, *errors, *(v for r in pipeline_ranges for v in r))):
                raise ValueError("Occupancy holdout produced a nonfinite result")
            rows.append(dict(
                case=case, progress=progress, layout=layout, bank=bank, draft=draft, width=width,
                active=n, brackets=[lo, hi],
                fn_seconds=actual[0], estimated_fn_seconds=estimate[0], fn_relative_error=errors[0],
                fw_seconds=actual[1], estimated_fw_seconds=estimate[1], fw_relative_error=errors[1],
                repeat_ranges_seconds=dict(measured=dict(zip(("fn", "fw"), map(list, actual_ranges), strict=True)),
                                           interpolated=dict(zip(("fn", "fw"), map(list, estimate_ranges), strict=True))),
                pipeline_pass_seconds=decision_interval(dict(measured=actual[0] / .4, interpolated=estimate[0] / .4),
                                                        lower_inclusive=False),
                eoq_normalized_backlog=decision_interval(dict(measured=sqrt(actual[1]), interpolated=sqrt(estimate[1])),
                                                         lower_inclusive=True),
                repeat_separated_pipeline_pass_seconds=separated_interval(*pipeline_ranges, lower_inclusive=False),
                repeat_separated_eoq_normalized_backlog=separated_interval(*eoq_ranges, lower_inclusive=True),
            ))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--probe-source", type=Path, required=True)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--gpu-uuid")
    cli.add_argument("--decision-intervals", action="store_true",
                     help="Also report hypothetical gate changes, not observed scheduling or formal calibration")
    cli.add_argument("--tail-holdout", action="store_true",
                     help="Compare interpolated versus directly measured interior occupancies in a tail report")
    args = cli.parse_args()
    if bool(args.report) != bool(args.gpu_uuid):
        cli.error("--report and --gpu-uuid must be supplied together")
    if args.decision_intervals and not args.report:
        cli.error("--decision-intervals requires a finished paired report")
    if args.tail_holdout and not args.report:
        cli.error("--tail-holdout requires a finished paired tail report")
    plan = read_json(args.plan)
    config, checkpoint, reference_sha, panels = read_frozen_batches(args.assets, args.reference, BATCH)
    verify_plan(plan, tokens=config["tokens"], checkpoint=checkpoint, reference_sha=reference_sha,
                panels=panels, probe_sha=sha256_file(args.probe_source))
    result = dict(diagnostic_only=True, plan_sha256=sha256_file(args.plan), cases=len(plan["cases"]))
    if "progress_shapes" in plan:
        result.update(progress_shapes=plan["progress_shapes"],
                      frozen_batches=len({case["case"] for case in plan["cases"]}))
    if args.report:
        report = read_json(args.report)
        result.update(report_sha256=sha256_file(args.report),
                      verified_measurements=verify_report(plan, report, args.gpu_uuid,
                                                          include_decision_intervals=args.decision_intervals))
        if args.tail_holdout:
            result["tail_holdout"] = tail_holdout(report)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
