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
from scripts.plan_huginn_ragged_calibration import progress_shapes, read_frozen_batches


BATCH, WIDTHS, DRAFTS = 64, (3, 8), (4, 8)
ARMS = {"four_bank": [0, 1, 2, 3], "two_bank": [0, 1, 0, 1]}
LAYOUTS = ("packed", "split")
PROGRESS = ("start", "midpoint", "skewed", "last")
FINAL_KIND = "huginn_ragged_kv_bank_control"
PROGRESS_KIND = "huginn_ragged_progress_kv_bank_control"
SHAPES = {(0, HUGINN_DEPTH, w) for w in WIDTHS} | {
    (0, d, w) for d, w in product(DRAFTS, WIDTHS)
} | {(d, HUGINN_DEPTH, max(WIDTHS)) for d in DRAFTS}


def verify_plan(plan, *, tokens, checkpoint, reference_sha, panels, probe_sha):
    kind = plan["kind"]
    requested = plan.get("progress_shapes", ())
    if (
        kind not in (FINAL_KIND, PROGRESS_KIND)
        or (plan["status"], plan["diagnostic_only"], plan["batch"], plan["arms"]) != ("plan", True, BATCH, ARMS)
        or (kind == PROGRESS_KIND and (not isinstance(requested, list) or not requested
            or any(name not in PROGRESS for name in requested) or len(set(requested)) != len(requested)))
        or (kind == FINAL_KIND and ("progress_shapes" in plan or "arena_max_context" in plan))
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
                expected_by_case[label] = {
                    shape["shape"]: dict(final, progress=shape, max_context=max(shape["contexts"]),
                                         arena_max_context=final["max_context"])
                    for shape in progress_shapes(prompts, tokens - 1, max(WIDTHS), share_identical_prompts=share)
                    if shape["shape"] in requested
                }
            else:
                expected_by_case[label] = {None: final}
        name = row.get("progress", {}).get("shape")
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


def check_layout(data, repeats):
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
    components = []
    for draft, width in product(DRAFTS, WIDTHS):
        ratios = []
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
        summary = {k: median(row[k] for row in ratios) for k in ratios[0]}
        components.append(dict(draft=draft, width=width, ratios=ratios, medians=summary))
    if components != data["component_ratios"]:
        raise ValueError("Reported cost ratios differ from recomputed paired timings")
    return {"paired_shapes": len(actual), "timing_pairs": len(actual) * repeats}


def verify_report(plan, report, gpu_uuid):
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
        checked = dict(case=case["case"], layouts={k: check_layout(layouts[k], plan["repeats"]) for k in LAYOUTS})
        if "progress" in case:
            checked.update(progress=case["progress"]["shape"], route_sha256=case["progress"]["route_sha256"])
        cases.append(checked)
    return cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--probe-source", type=Path, required=True)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--gpu-uuid")
    args = cli.parse_args()
    if bool(args.report) != bool(args.gpu_uuid):
        cli.error("--report and --gpu-uuid must be supplied together")
    plan = read_json(args.plan)
    config, checkpoint, reference_sha, panels = read_frozen_batches(args.assets, args.reference, BATCH)
    verify_plan(plan, tokens=config["tokens"], checkpoint=checkpoint, reference_sha=reference_sha,
                panels=panels, probe_sha=sha256_file(args.probe_source))
    result = dict(diagnostic_only=True, plan_sha256=sha256_file(args.plan), cases=len(plan["cases"]))
    if "progress_shapes" in plan:
        result.update(progress_shapes=plan["progress_shapes"],
                      frozen_batches=len({case["case"] for case in plan["cases"]}))
    if args.report:
        result.update(report_sha256=sha256_file(args.report),
                      verified_measurements=verify_report(plan, read_json(args.report), args.gpu_uuid))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
