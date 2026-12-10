"""Recompute the formal SGLang-only SpecBench pair from its frozen inputs."""

import argparse
from math import isclose, isfinite
from pathlib import Path
from uuid import UUID

from bench.common import digest, project_path, write_json
from bench.latency import latency_fields
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, SAMPLING_PROTOCOL
from scripts.a800_failure import memory_failure
from scripts.audit_shared_a800 import A800
from scripts.audit_specbench_drift import classify_differences, rebuilt_requests
from scripts.replay_specbench_hf_sampling import pinned_artifact
from scripts.run_specbench_hf import FULL_COUNTS, PAPER_THROUGHPUT, add_input_arguments, load_inputs, resolve_input_profile
from scripts.run_specbench_shared import (
    AR_LAYOUT_FIELDS, CONCURRENCY, PREFILL_TOKENS, SINGLE_PASS_KIND, TRANSCRIPT_FIELDS, compare_shared,
    meets_batch_requirement, specbench_arena,
)


ARMS = ("ar", "loopfill")
OPTIONS = dict(indexed=True, nodes=16, topk=2, suffix_budget=4, scale=.7, requery=True)


def fingerprint(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_arm(packet, arm, first, parents, setup):
    rows = packet["turns"]
    if rows.keys() != first.keys() | parents.keys():
        raise ValueError(f"{arm} did not replay the frozen SpecBench turns")
    elapsed = packet["seconds"]
    if (type(elapsed) not in (float, int) or not isfinite(elapsed) or elapsed <= 0
            or any(type(packet[field]) is not int or packet[field] < 0 for field in AR_LAYOUT_FIELDS)
            or not 0 < packet["max_forward_requests"] <= setup["batch"]):
        raise ValueError(f"{arm} has invalid wall time or batch counters")
    completed = set()
    output_hashes = []
    for rid, row in rows.items():
        parent = parents.get(rid)
        if parent is not None and parent not in completed:
            raise ValueError(f"{arm} completed a follow-up before its frozen parent")
        if parent is None:
            prompt = first[rid].prompt
            if (row["prompt_sha256"], row["prompt_tokens"]) != (digest(prompt), len(prompt)):
                raise ValueError(f"{arm} changed an initial prompt")
        tokens = row["output_tokens"]
        prompt_tokens = row["prompt_tokens"]
        if (type(tokens) is not int or not 0 < tokens <= setup["max_new_tokens"]
                or type(prompt_tokens) is not int or not 0 < prompt_tokens <= setup["context"] - setup["max_new_tokens"]
                or row["stop"] not in ("eos", "length") or row["stop"] == "length" and tokens != setup["max_new_tokens"]
                or any(not fingerprint(row[k]) for k in ("prompt_sha256", "output_sha256"))):
            raise ValueError(f"{arm} has invalid turn output or context lengths")
        steps, lanes = row["loop_steps"], row["loop_rows"]
        if (type(steps) is not int or type(lanes) is not int or not 0 <= steps <= lanes
                or arm == "ar" and (steps != setup["target_depth"] * (tokens - 1) or lanes != steps)):
            raise ValueError(f"{arm} has invalid recurrent decode counters")
        seconds = row["request_seconds"]
        if (type(seconds) not in (int, float) or not isfinite(seconds) or not 0 < seconds <= elapsed
                or any(row[k] != v for k, v in latency_fields(
                    seconds, row["ttft_seconds"], tokens, "continuous_shared_engine").items())):
            raise ValueError(f"{arm} has invalid per-turn timing")
        completed.add(rid)
        output_hashes.append(row["output_sha256"])
    history = None if arm == "ar" else dict(sequences=len(output_hashes), sha256=digest(output_hashes))
    total = sum(row["output_tokens"] for row in rows.values())
    if (packet["final_history"] != history or packet["tokens"] != total
            or packet["output_tokens_per_second"] != total / elapsed):
        raise ValueError(f"{arm} history or throughput differs from the measured turns")
    return total / elapsed


def audit(report, inputs, turns, requests, *, batch, gpu_uuid):
    setup = report["setup"]
    status = report["status"]
    base = dict(kind="specbench-sglang-single-pass-audit-v1", model=inputs["model"], batch=batch, gpu_uuid=gpu_uuid,
                cohort_sha256=inputs["cohort_sha256"], status=status, shared_ar_throughput_ratio=None)
    if ((report["kind"], report["schema_version"], setup["profile"], setup["model"], setup["batch"], setup["dtype"])
            != (SINGLE_PASS_KIND, 1, PAPER_THROUGHPUT, inputs["model"], batch, "bfloat16")):
        raise ValueError("Expected the frozen BF16 single-pass SpecBench workload")
    if {"mapping_rows", "logical_kv_slots", "kv_capacity_mode"} & setup.keys():
        mode = setup.get("kv_capacity_mode")
        arena = specbench_arena(batch, inputs["context"], OPTIONS["nodes"],
                               setup["logical_kv_slots"] if mode == "shared_logical_cap" else None)
        if mode not in (None, "shared_logical_cap") or any(setup.get(k) != value for k, value in arena.items()):
            raise ValueError("SpecBench shared KV geometry differs from the recorded run")
        base["arena"] = arena
    if status == "failed":
        failure = report["failure"]
        recorded_gpu = setup.get("gpu_uuid")
        if (memory_failure(failure["signal"]) != {k: failure[k] for k in ("kind", "signal")}
                or not failure.get("stage") or report["shared_ar_throughput_ratio"] is not None
                or recorded_gpu is not None and recorded_gpu != gpu_uuid.removeprefix("GPU-")
                or any(setup[k] != value for k, value in inputs.items() if k in setup)):
            raise ValueError("SpecBench failure lacks explicit memory evidence")
        return dict(base, failure=failure, gpu_identity_verified=recorded_gpu is not None)
    if (status not in ("ok", "mismatch", "insufficient_batch")
            or any(setup.get(k) != v for k, v in inputs.items())
            or (setup["repeats"], setup["gpu"], setup["gpu_uuid"], setup["deterministic"], setup["history"],
                setup["prefill_chunk_tokens"], setup["loopfill"], setup["prefix_cache"], setup["cuda_graph"], setup["admission"])
            != (1, A800, gpu_uuid.removeprefix("GPU-"), True, "online", PREFILL_TOKENS, OPTIONS, False, False,
                "closed_loop_followups_first")
            or report["measurement_scope"] != "shared_sglang" or report["independent_reference_verified"] is not False
            or report["independent_reference_sha256"] is not None):
        raise ValueError("SpecBench receipt differs from the prescribed same-card single pass")
    pair, = report["pairs"]
    arms = pair["arms"]
    if (pair["repeat"] != 0 or tuple(pair["order"]) != ARMS or arms.keys() != set(ARMS)
            or any(pair[k] is not None for k in ("hf_differences", "independent_hf_match"))):
        raise ValueError("Expected one shared SGLang AR/LoopFill pair")
    first = {request.request_id: request for request in requests}
    parents = {turns.next_turn[rid][1]: rid for rid in first if rid in turns.next_turn}
    if (len(first), len(first) + len(parents)) != FULL_COUNTS or first.keys() & parents.keys():
        raise ValueError("SpecBench audit requires the complete frozen conversation set")
    rates = {arm: verify_arm(arms[arm], arm, first, parents, setup) for arm in ARMS}

    output_ids = pair.get("output_token_ids")
    if "shared_output_token_ids" in pair:
        if output_ids is not None:
            raise ValueError("SpecBench receipt stores conflicting token evidence")
        output_ids = dict.fromkeys(ARMS, pair["shared_output_token_ids"])
    witnesses, changed, stopped = [], [], []
    evidence = "paired_turn_fingerprints"
    if output_ids is not None:
        if output_ids.keys() != set(ARMS) or any(type(t) is not int or t < 0 for by_turn in output_ids.values()
                                                for ids in by_turn.values() for t in ids):
            raise ValueError("Invalid archived SpecBench output tokens")
        rebuilt = {arm: rebuilt_requests(turns, requests, output_ids[arm], arms[arm]["turns"]) for arm in ARMS}
        differences = compare_shared(arms, output_ids)
        witnesses, changed, stopped = classify_differences(
            "loopfill_vs_shared_ar", differences, 0, rebuilt["loopfill"], rebuilt["ar"],
            output_ids["loopfill"], output_ids["ar"],
        )
        evidence = "reconstructed_conversation_tokens"
    else:
        differences = {}
        for rid in first.keys() | parents.keys():
            left, right = (arms[arm]["turns"][rid] for arm in ARMS)
            if any(left[k] != right[k] for k in TRANSCRIPT_FIELDS):
                raise ValueError("Disagreement without archived SpecBench output tokens")
    batched = all(meets_batch_requirement(packet, batch) for packet in arms.values())
    expected_status = "mismatch" if differences else "ok" if batched else "insufficient_batch"
    ratio = rates["loopfill"] / rates["ar"] if expected_status == "ok" else None
    if (pair["differences"] != differences or pair["shared_ar_match"] is not (not differences)
            or pair["complete_corpus"] is not True or pair["full_concurrency_observed"] is not batched
            or status != expected_status):
        raise ValueError("SpecBench verdict differs from the audited outputs or realized batch")
    for reported in (pair["shared_ar_throughput_ratio"], report["shared_ar_throughput_ratio"]):
        if (ratio is None and reported is not None or ratio is not None and
                (type(reported) not in (int, float) or not isclose(reported, ratio, rel_tol=1e-12))):
            raise ValueError("SpecBench ratio differs from the audited output throughput")
    return base | dict(shared_ar_throughput_ratio=ratio, evidence=evidence, throughput_tokens_per_second=rates,
                       full_concurrency_observed=batched, comparisons=len(first) + len(parents),
                       witnesses=witnesses, changed_inputs=changed, termination_differences=stopped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--batch", type=int, choices=CONCURRENCY, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--fixed-cdf", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    try:
        resolve_input_profile(args)
        if (args.output.exists() or args.profile != PAPER_THROUGHPUT or args.limit is not None
                or args.gpu_uuid != f"GPU-{UUID(args.gpu_uuid.removeprefix('GPU-'))}"):
            raise ValueError("Use the full paper workload, exact GPU UUID and a new audit path")
        protocol = FIXED_CDF_PROTOCOL if args.fixed_cdf else SAMPLING_PROTOCOL
        _, turns, requests, setup = load_inputs(args, sampling_protocol=protocol)
        report = pinned_artifact(args.report, args.report_sha256)
        result = audit(report, setup, turns, requests, batch=args.batch, gpu_uuid=args.gpu_uuid)
        write_json(args.output, dict(result, report_sha256=args.report_sha256))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
