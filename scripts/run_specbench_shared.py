"""Run paired AR/LoopFill continuous SpecBench conversations on one ModelRunner."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path
import socket
import sys
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import ROOT, UPSTREAM, decode_json_bytes, digest, git_revision, project_path, write_json
from bench.latency import latency_fields
from bench.recurrent.benchmark import LoopFillHistory, policy_for, token_difference
from bench.recurrent.matrix import HUGINN_DEPTH, OURO_DEPTH, sha256_file
from bench.recurrent.runtime import Runtime
from scripts.run_specbench_hf import (
    FULL_COUNTS, PAPER_CONTEXT, PAPER_THROUGHPUT, PAPER_TOKENS, add_input_arguments, load_inputs,
    resolve_input_profile, verify_reference,
)


PREFILL_TOKENS = 128
CONCURRENCY = (1, 2, 4, 8, 16)


def load_verified_reference(path, expected_sha256, setup, turns, requests):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("HF reference file digest differs")
    return verify_reference(decode_json_bytes(path, payload), setup, turns, requests)


def measure_arm(runtime, turns, requests, arm, *, depth, loopfill, history_mode, synchronize, clock=perf_counter):
    history = LoopFillHistory(history_mode, indexed=True) if arm == "loopfill" else None
    kwargs = dict(loopfill, history=history.lookup) if history is not None else None
    completed = {}

    def finish(request, result):
        completed[request.request_id] = request, result
        if history is not None:
            history.complete(request, result)

    synchronize()
    begin = clock()
    result = runtime.run(
        requests, policy_for(arm, 1, kwargs, depth=depth), continuous=True, on_complete=finish,
        on_followup=turns.followup, prefill_chunk_tokens=PREFILL_TOKENS,
    )
    synchronize()
    elapsed = clock() - begin
    expected = {request.request_id for request in requests}
    expected.update(turns.next_turn[rid][1] for rid in tuple(expected) if rid in turns.next_turn)
    if completed.keys() != expected or result.requests.keys() != expected or elapsed <= 0:
        raise ValueError("The continuous replay did not complete the entire conversation cohort")
    rows = {}
    for rid, (request, output) in completed.items():
        if not output.tokens or len(output.tokens) > request.max_new_tokens:
            raise ValueError(f"Unexpected generation length: {rid}")
        rows[rid] = dict(
            prompt_sha256=digest(request.prompt), prompt_tokens=len(request.prompt),
            output_sha256=digest(output.tokens), output_tokens=len(output.tokens), stop=output.stop,
            loop_steps=output.loop_steps, loop_rows=output.loop_rows,
            **latency_fields(output.request_seconds, output.ttft_seconds, len(output.tokens), "continuous_shared_engine"),
        )
    tokens = sum(row["output_tokens"] for row in rows.values())
    packet = dict(
        seconds=elapsed, tokens=tokens, output_tokens_per_second=tokens / elapsed, turns=rows,
        max_forward_requests=result.max_forward_requests, mixed_forwards=result.mixed_forwards,
        recurrent_forwards=result.forwards, max_decode_lanes=result.max_width,
        prefill_steps=result.prefill_steps, interleaved_prefill_steps=result.interleaved_prefill_steps,
        max_prefill_tokens=result.max_prefill_tokens, final_history=history.fingerprint() if history else None,
    )
    return packet, {rid: output.tokens for rid, (_, output) in completed.items()}


def run_pair(runtime, turns, requests, repeat, *, depth, loopfill, history_mode, synchronize, hf_turns=None,
             clock=perf_counter):
    order = ("ar", "loopfill") if repeat % 2 == 0 else ("loopfill", "ar")
    results, tokens = {}, {}
    for arm in order:
        results[arm], tokens[arm] = measure_arm(
            runtime, turns, requests, arm, depth=depth, loopfill=loopfill, history_mode=history_mode,
            synchronize=synchronize, clock=clock,
        )
    ar, spec = results["ar"], results["loopfill"]
    differences = {}
    for rid, row in ar["turns"].items():
        other = spec["turns"][rid]
        input_differs = row["prompt_sha256"] != other["prompt_sha256"]
        difference = token_difference(tokens["loopfill"][rid], tokens["ar"][rid])
        stop_differs = row["stop"] != other["stop"]
        if input_differs or difference is not None or stop_differs:
            differences[rid] = dict(input_differs=input_differs, first_token_difference=difference,
                                    stop_differs=stop_differs)
    full = (len(requests), len(ar["turns"])) == FULL_COUNTS
    batched = all(p["max_forward_requests"] == runtime.max_active
                  and (runtime.max_active == 1 or p["mixed_forwards"] > 0)
                  and 0 < p["max_prefill_tokens"] <= PREFILL_TOKENS for p in results.values())
    hf_differences = None
    if hf_turns is not None:
        hf_differences = {arm: {} for arm in results}
        for arm, packet in results.items():
            if packet["turns"].keys() != hf_turns.keys():
                raise ValueError(f"HF and measured {arm} turn coverage differs")
            for rid, row in packet["turns"].items():
                expected = hf_turns[rid]
                input_differs = row["prompt_sha256"] != expected["prompt_sha256"]
                # Once first-turn outputs diverge, the follow-up is a different input.
                difference = None if input_differs else token_difference(tokens[arm][rid], expected["token_ids"])
                stop_differs = row["stop"] != expected["stop"]
                if input_differs or difference is not None or stop_differs:
                    hf_differences[arm][rid] = dict(input_differs=input_differs, first_token_difference=difference,
                                                    stop_differs=stop_differs)
    return dict(
        repeat=repeat, order=order, arms=results, complete_corpus=full, full_concurrency_observed=batched,
        shared_ar_match=not differences, differences=differences,
        independent_hf_match=None if hf_differences is None else not any(hf_differences.values()),
        hf_differences=hf_differences,
        shared_ar_throughput_ratio=None,
    )


def finalize(report):
    pairs = report["pairs"]
    setup = report["setup"]
    if len(pairs) != setup["repeats"]:
        raise ValueError("Cannot finalize an incomplete SpecBench replay")
    hf_required = report.get("independent_reference_sha256") is not None
    report["independent_reference_verified"] = hf_required and all(
        p.get("independent_hf_match") is True for p in pairs
    )
    exact = all(p["shared_ar_match"] for p in pairs) and (
        not hf_required or report["independent_reference_verified"]
    )
    report["status"] = "ok" if exact else "mismatch"
    comparable = report["status"] == "ok" and all(
        p["complete_corpus"] and p["full_concurrency_observed"] for p in pairs
    )
    if setup.get("profile") == PAPER_THROUGHPUT:
        comparable &= (
            report["independent_reference_verified"] and setup["conversations"] == FULL_COUNTS[0]
            and setup["batch"] in CONCURRENCY and setup["context"] >= PAPER_CONTEXT
            and (setup["dtype"], setup["temperature"], setup["max_new_tokens"], setup["prefill_chunk_tokens"])
            == ("bfloat16", 1, PAPER_TOKENS, PREFILL_TOKENS)
        )
    for pair in pairs:
        arms = pair["arms"]
        pair["shared_ar_throughput_ratio"] = (
            arms["ar"]["seconds"] / arms["loopfill"]["seconds"] if comparable else None
        )
    return report


def load_executor(args, path, capacity, max_rows):
    if args.model == "huginn-3.5b":
        from bench.recurrent.sglang_huginn import load_sglang_huginn, verify_huginn_backend

        backend = args.huginn_backend_root.resolve()
        backend_hash = verify_huginn_backend(
            backend, loopspec_commit=git_revision(UPSTREAM["loopspec"]),
            copyloop_commit=git_revision(UPSTREAM["copyloop"]),
        )
        sys.path.insert(0, str(backend))
        try:
            return load_sglang_huginn(
                path, HUGINN_DEPTH, capacity, max_rows, coda_depths=(4, 8, HUGINN_DEPTH),
                context=args.context, seed=args.seed, deterministic=args.deterministic, compact_kv=True,
                mem_fraction_static=args.mem_fraction,
            ), backend_hash
        finally:
            sys.path.pop(0)
    from bench.recurrent.sglang_ouro import SGLangOuroExecutor, load_recurrent_runner

    sys.path.insert(0, str(UPSTREAM["loopspec"]))
    try:
        runner, make_state = load_recurrent_runner(
            path, OURO_DEPTH * capacity, max_rows, dtype=args.dtype, context=args.context,
            seed=args.seed, deterministic=args.deterministic, mem_fraction_static=args.mem_fraction,
        )
        return SGLangOuroExecutor(runner, OURO_DEPTH, capacity, max_rows, make_state), None
    finally:
        sys.path.pop(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--huginn-backend-root", type=Path)
    parser.add_argument("--batch", type=int, choices=CONCURRENCY, required=True)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--history", choices=("local-only", "online"), default="online")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1, help="Conversations per arm before measuring")
    parser.add_argument("--mem-fraction", type=float)
    parser.add_argument("--hf-reference", type=Path)
    parser.add_argument("--hf-reference-sha256")
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    try:
        resolve_input_profile(args)
    except ValueError as error:
        parser.error(str(error))
    if args.profile == PAPER_THROUGHPUT and args.limit is None and args.hf_reference is None:
        parser.error("A full LoopFill paper-workload run requires an independent HF reference")
    huginn = args.model == "huginn-3.5b"
    if (args.output.exists() or (args.huginn_backend_root is not None) != huginn
            or huginn and args.dtype != "bfloat16" or args.repeats < 1 or args.nodes < 0
            or args.warmup < 0 or args.warmup > FULL_COUNTS[0]
            or args.limit is not None and not args.batch <= args.limit < FULL_COUNTS[0]
            or (args.hf_reference is None) != (args.hf_reference_sha256 is None)
            or args.mem_fraction is not None and not (math.isfinite(args.mem_fraction) and 0 < args.mem_fraction < 1)):
        parser.error("Invalid replay options or existing output")
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin exactly one physical GPU")
    model, turns, requests, setup = load_inputs(args)
    hf_turns = None
    if args.hf_reference is not None:
        hf_turns = load_verified_reference(args.hf_reference, args.hf_reference_sha256, setup, turns, requests)
    if args.warmup > len(requests):
        raise ValueError("Warmup exceeds the replay request count")
    rows = args.batch * (args.nodes + 1)
    capacity = args.batch * (args.context + args.nodes + 1)
    executor, backend_hash = load_executor(args, model, capacity, rows)
    depth = setup["target_depth"]
    runtime = Runtime(executor, args.batch, rows)
    loopfill = dict(indexed=True, nodes=args.nodes, topk=2, suffix_budget=4, scale=0.7, requery=True)
    common = dict(depth=depth, loopfill=loopfill, history_mode=args.history, synchronize=torch.cuda.synchronize)
    device = torch.cuda.get_device_properties(0)
    report = dict(
        schema_version=1, kind="specbench_shared_continuous_pair", independent_reference_verified=False,
        independent_reference_sha256=args.hf_reference_sha256,
        measurement_scope="shared_sglang",
        setup=dict(
            setup, batch=args.batch, deterministic=args.deterministic, prefix_cache=False, cuda_graph=False,
            prefill_chunk_tokens=PREFILL_TOKENS, repeats=args.repeats, warmup=args.warmup,
            history=args.history, loopfill=loopfill, host=socket.gethostname(),
            gpu=device.name, gpu_uuid=str(device.uuid), backend_sha256=backend_hash,
            git_commit=git_revision(ROOT), driver_sha256=sha256_file(Path(__file__)),
            runtime={pkg: version(pkg) for pkg in ("sglang", "torch", "triton")},
            mapping_rows=rows, logical_kv_slots=capacity, memory_fraction=args.mem_fraction,
            admission="closed_loop_followups_first", stop="tokenizer_eos_or_max_new_tokens",
        ),
        pairs=[], status="running",
    )
    if args.warmup:
        for arm in ("ar", "loopfill"):
            measure_arm(runtime, turns, requests[:args.warmup], arm, **common)
    write_json(args.output, report)
    for repeat in range(args.repeats):
        pair = run_pair(runtime, turns, requests, repeat, hf_turns=hf_turns, **common)
        report["pairs"].append(pair)
        print(f"repeat {repeat + 1}/{args.repeats}: {len(pair['differences'])} turn differences", flush=True)
        write_json(args.output, report)
    write_json(args.output, finalize(report))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
