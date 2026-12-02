"""Measure LoopFill's single-request decode speed against one shared SGLang AR."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
from traceback import format_exception_only

from bench.common import MODELS, ROOT, digest, git_revision, project_path, read_json
from bench.recurrent.benchmark import LoopFillHistory, run_arm, token_difference
from bench.recurrent.cell_checkpoint import CellCheckpoint
from bench.recurrent.matrix import HUGINN_DEPTH, OURO_DEPTH, sha256_file
from bench.recurrent.runtime import Request, Runtime
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, PositionSampling
from scripts.a800_failure import memory_failure
from scripts.freeze_loopfill_decode import COUNTS, OUTPUT_TOKENS, verify_panel
from scripts.run_shared_a800_cell import lease_idle_gpu, verify_upstream
from scripts.run_specbench_hf import stop_reason
from scripts.run_specbench_shared import PREFILL_TOKENS, load_executor


ARMS = ("ar", "loopfill")
OPTIONS = dict(indexed=True, nodes=16, topk=2, suffix_budget=4, scale=0.7, requery=True)
KIND = "loopfill-paper-decode-single-pass-v1"


def measure(runtime, request, arm, depth, history):
    result, _ = run_arm(runtime, [request], arm, 1, loopfill=OPTIONS, history=history,
                        target_depth=depth, prefill_chunk_tokens=PREFILL_TOKENS)
    row = result.requests[request.request_id]
    if row.stop != stop_reason(request, row.tokens):
        raise ValueError(f"Generation stopped at the wrong token: {request.request_id}")
    if row.ttft_seconds is None or not 0 <= row.ttft_seconds <= row.request_seconds:
        raise ValueError("Missing synchronized prefill boundary")
    decoded = len(row.tokens) - 1
    return dict(output_tokens=len(row.tokens), output_sha256=digest(row.tokens), stop=row.stop,
                decoded_tokens=decoded, loop_steps=row.loop_steps, loop_rows=row.loop_rows,
                decode_seconds=row.request_seconds - row.ttft_seconds if decoded else 0.0), row.tokens


def measure_case(runtime, request, dataset, slot, depth, history):
    order = ARMS if slot % 2 == 0 else ARMS[::-1]
    packets, outputs = {}, {}
    for arm in order:
        packets[arm], outputs[arm] = measure(runtime, request, arm, depth, history)
    first_difference = token_difference(outputs["loopfill"], outputs["ar"])
    return dict(samples=[request.request_id], dataset=dataset, input_sha256=digest(request.prompt),
                order=order, arms=packets, first_difference=first_difference,
                loopfill_tokens=outputs["loopfill"],
                **({"ar_tokens": outputs["ar"]} if first_difference is not None else {}))


def validate_case(row, request, dataset, slot, depth):
    expected_order = ARMS if slot % 2 == 0 else ARMS[::-1]
    if (row["samples"] != [request.request_id] or row["dataset"] != dataset
            or row["input_sha256"] != digest(request.prompt) or tuple(row["order"]) != expected_order
            or row["arms"].keys() != set(ARMS)):
        raise ValueError("Decode case differs from the frozen inputs or arm order")
    loopfill = row["loopfill_tokens"]
    ar = row.get("ar_tokens", loopfill)
    first_difference = token_difference(loopfill, ar)
    if row["first_difference"] != first_difference or ("ar_tokens" in row) != (first_difference is not None):
        raise ValueError("Decode case mismatch evidence differs from the recorded tokens")
    for arm, tokens in (("ar", ar), ("loopfill", loopfill)):
        stats = row["arms"][arm]
        decoded, steps, rows = (stats[k] for k in ("decoded_tokens", "loop_steps", "loop_rows"))
        seconds = stats["decode_seconds"]
        if (stats["output_tokens"] != len(tokens) or stats["output_sha256"] != digest(tokens)
                or stats["stop"] != stop_reason(request, tokens) or decoded != len(tokens) - 1
                or type(decoded) is not int or type(steps) is not int or type(rows) is not int
                or not 0 <= steps <= rows or bool(steps) != bool(decoded)
                or arm == "ar" and (steps != depth * decoded or rows != steps)
                or not isfinite(seconds) or seconds < 0 or bool(seconds) != bool(decoded)):
            raise ValueError(f"Invalid decode timing or output evidence for {arm}")


def summarize(rows, depth):
    output = {}
    for dataset in COUNTS:
        group = [row for row in rows if row["dataset"] == dataset]
        exact = sum(row["first_difference"] is None for row in group)
        seconds = {arm: sum(row["arms"][arm]["decode_seconds"] for row in group) for arm in ARMS}
        steps = sum(row["arms"]["loopfill"]["loop_steps"] for row in group)
        decoded = sum(row["arms"]["loopfill"]["decoded_tokens"] for row in group)
        eligible = bool(group) and exact == len(group) and min(seconds.values()) > 0 and steps > 0
        output[dataset] = dict(cases=len(group), exact=exact,
                               decode_speedup=seconds["ar"] / seconds["loopfill"] if eligible else None,
                               gamma=depth * decoded / steps if eligible else None)
    metrics = ("decode_speedup", "gamma")
    complete = all(row["decode_speedup"] is not None for row in output.values())
    return dict(datasets=output, arithmetic_mean={
        key: mean(row[key] for row in output.values()) if complete else None for key in metrics
    })


def requests_for(args, panel, manifest):
    records = verify_panel(panel, args.model, manifest)
    eos = panel["models"][args.model]["eos"]
    if type(eos) is not int or eos < 0:
        raise ValueError("A verified checkpoint EOS is required")
    work = []
    for row in records:
        rid = row["request_id"]
        prompt = tuple(row["tokens"][args.model])
        if len(prompt) + OUTPUT_TOKENS > args.context:
            raise ValueError(f"Frozen request exceeds available context: {rid}")
        sampling = (PositionSampling(args.temperature, args.seed, rid, FIXED_CDF_PROTOCOL)
                    if args.temperature else None)
        work.append((row["dataset"], Request(rid, prompt, OUTPUT_TOKENS, frozenset((eos,)), sampling=sampling)))
    return work


def audit_report(report, header, work):
    setup = report["setup"]
    depth = HUGINN_DEPTH if setup["model"] == "huginn-3.5b" else OURO_DEPTH
    if ((report["kind"], report["schema_version"]) != (KIND, 1)
            or any(setup[key] != value for key, value in header["setup"].items())
            or (setup["batch"], setup["options"], setup["prefill_chunk_tokens"], setup["target_depth"])
            != (1, OPTIONS, PREFILL_TOKENS, depth) or not setup["gpu_uuid"].startswith("GPU-")
            or len(report["cases"]) != len(work)):
        raise ValueError("Expected a complete, same-protocol LoopFill decode receipt")
    for slot, (row, (dataset, request)) in enumerate(zip(report["cases"], work, strict=True)):
        validate_case(row, request, dataset, slot, depth)
    summary = summarize(report["cases"], depth)
    exact = all(row["first_difference"] is None for row in report["cases"])
    if summary != report["summary"] or report["status"] != ("ok" if exact else "mismatch"):
        raise ValueError("Decode receipt disagrees with the reconstructed verdict or timing")
    return summary


def execute(args, model_path, work, header, gpu_uuid):
    import torch

    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != gpu_uuid.removeprefix("GPU-"):
        raise ValueError("Expected the leased physical A800 GPU")
    depth = HUGINN_DEPTH if args.model == "huginn-3.5b" else OURO_DEPTH
    rows = OPTIONS["nodes"] + 1
    header["setup"].update(target_depth=depth, options=OPTIONS, batch=1, prefill_chunk_tokens=PREFILL_TOKENS,
                           gpu_uuid=gpu_uuid, commit=git_revision(ROOT), upstream=verify_upstream(depth == HUGINN_DEPTH),
                           runtime={pkg: version(pkg) for pkg in ("sglang", "torch", "triton")},
                           memory_fraction=args.mem_fraction,
                           backend_sha256=sha256_file(args.huginn_backend_root / "benchmark_backend_manifest.json")
                           if args.huginn_backend_root is not None else None)
    checkpoint = CellCheckpoint(args.output, header, [(r.request_id,) for _, r in work],
                                timing=False, resume=args.resume)
    stage = "setup"
    with checkpoint.open():
        try:
            executor, backend = load_executor(args, model_path, args.context + rows, rows)
            if backend != header["setup"]["backend_sha256"]:
                raise ValueError("Huginn backend fingerprint changed at load")

            def clock():
                # B=1 has only boundary timestamps. Retain scheduling and
                # suffix lookup, and finish GPU work at prefill and completion.
                torch.cuda.synchronize()
                return perf_counter()

            runtime = Runtime(executor, 1, rows, clock=clock)
            replayed = {name: [] for name in COUNTS}
            for slot, (row, (dataset, request)) in enumerate(zip(checkpoint.rows, work)):
                validate_case(row, request, dataset, slot, depth)
                replayed[dataset].append(row["loopfill_tokens"])
            histories = {name: LoopFillHistory("online", indexed=True, frozen=outputs)
                         for name, outputs in replayed.items()}
            stage = "warmup"
            sample = work[0][1]
            warmup = Request(sample.request_id, sample.prompt, 4, sample.eos_ids, sampling=sample.sampling)
            for arm in ARMS:
                measure(runtime, warmup, arm, depth, None)
            stage = "decode"
            for slot in range(checkpoint.completed_cases, len(work)):
                dataset, request = work[slot]
                row = measure_case(runtime, request, dataset, slot, depth, histories[dataset])
                validate_case(row, request, dataset, slot, depth)
                checkpoint.append([row])
                print(f"{args.model} temperature={args.temperature} {slot + 1}/{len(work)} {request.request_id} "
                      f"{'match' if row['first_difference'] is None else 'mismatch'}", flush=True)
            report = summarize(checkpoint.rows, depth)
            matched = all(row["first_difference"] is None for row in checkpoint.rows)
            checkpoint.finish("ok" if matched else "mismatch", summary=report)
            return 0 if matched else 1
        except (RuntimeError, ValueError) as error:
            line = format_exception_only(type(error), error)[0].split("\n", 1)[0]
            if failure := memory_failure(line):
                checkpoint.fail(stage=stage, **failure)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--huginn-backend-root", type=Path)
    parser.add_argument("--temperature", type=int, choices=(0, 1), required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--gpu", type=int, choices=(4, 5, 6, 7), required=True)
    parser.add_argument("--mem-fraction", type=float)
    parser.add_argument("--output", type=project_path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--audit-only", action="store_true", help="Recompute a terminal output from frozen inputs")
    args = parser.parse_args()
    args.dtype, args.deterministic = "bfloat16", True
    if ((args.huginn_backend_root is not None) != (args.model == "huginn-3.5b") or args.context < 1024
            or not 0 <= args.seed < 2**64 or (args.resume or args.audit_only) != args.output.is_file()
            or args.mem_fraction is not None and not 0 < args.mem_fraction < 1
            or sha256_file(args.cohort) != args.cohort_sha256):
        parser.error("Invalid model controls, output path, or frozen cohort digest")
    model = args.assets.resolve() / "models" / MODELS[args.model]
    manifest = read_json(model / "benchmark_manifest.json")
    if not manifest["weights_verified"]:
        parser.error("Use a verified local checkpoint")
    panel = read_json(args.cohort)
    work = requests_for(args, panel, manifest["manifest_sha256"])
    header = dict(kind=KIND, schema_version=1, setup=dict(
        model=args.model, model_manifest_sha256=manifest["manifest_sha256"], cohort_sha256=args.cohort_sha256,
        dtype=args.dtype, deterministic=args.deterministic, context=args.context, max_new_tokens=OUTPUT_TOKENS,
        temperature=args.temperature, seed=args.seed, history="online_within_dataset",
        sampling_protocol=FIXED_CDF_PROTOCOL if args.temperature else "greedy",
        scope="A800-64-case-sample-of-paper-decode-workload",
    ))
    if args.plan_only:
        print(json.dumps(dict(setup=header["setup"], cases=Counter(dataset for dataset, _ in work),
                              longest_prompt=max(len(r.prompt) for _, r in work))))
        return 0
    if args.audit_only:
        print(json.dumps(audit_report(read_json(args.output), header, work)))
        return 0
    with lease_idle_gpu(args.gpu) as (uuid, _):
        # Keep CUDA initialization behind the physical GPU lease.
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        return execute(args, model, work, header, uuid)


if __name__ == "__main__":
    raise SystemExit(main())
