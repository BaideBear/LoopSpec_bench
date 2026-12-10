"""Run paired AR/LoopFill continuous SpecBench conversations on one ModelRunner."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path
import socket
import sys
from time import perf_counter
from traceback import format_exception_only

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import ROOT, UPSTREAM, decode_json_bytes, digest, git_revision, project_path, write_json
from bench.latency import latency_fields
from bench.recurrent.benchmark import LoopFillHistory, policy_for, token_difference
from bench.recurrent.matrix import HUGINN_DEPTH, OURO_DEPTH, sha256_file
from bench.recurrent.runtime import Runtime
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, SAMPLING_PROTOCOL
from scripts.a800_failure import memory_failure
from scripts.run_specbench_hf import (
    FULL_COUNTS, PAPER_CONTEXT, PAPER_THROUGHPUT, PAPER_TOKENS, add_input_arguments, load_inputs,
    resolve_input_profile, verify_reference,
)


PREFILL_TOKENS = 128
CONCURRENCY = (1, 2, 4, 8, 16)
DRIFT_KIND = "specbench_shared_numeric_drift_collection"
FIRST_AR_KIND = "specbench_shared_unpaired_ar_transcript"
SINGLE_PASS_KIND = "specbench_shared_continuous_single_pass_v2"
TRANSCRIPT_FIELDS = ("prompt_sha256", "prompt_tokens", "output_sha256", "output_tokens", "stop")
AR_LAYOUT_FIELDS = (
    "max_forward_requests", "mixed_forwards", "recurrent_forwards", "max_decode_lanes",
    "prefill_steps", "interleaved_prefill_steps", "max_prefill_tokens",
)


def specbench_arena(batch, context, nodes, logical_cap=None):
    """Bound the shared allocator independently of per-request context and concurrency."""
    per_request = context + nodes + 1
    geometry = dict(mapping_rows=batch * (nodes + 1), logical_kv_slots=batch * per_request)
    if logical_cap is not None:
        if type(logical_cap) is not int or not per_request <= logical_cap < geometry["logical_kv_slots"]:
            raise ValueError("KV cap must fit one full request and be below the uncapped shared arena")
        geometry.update(logical_kv_slots=logical_cap, kv_capacity_mode="shared_logical_cap")
    return geometry


class FirstSampleAudit:
    """Keep the shared AR sampler's actual evidence at the first HF disagreement."""

    def __init__(self, reference):
        self.reference = reference
        self.tokens = {}
        self.prompt_lengths = {}
        self.skipped = set()
        self.differences = {}

    def write(self, slots, tokens):
        self.tokens.update(zip(slots, tokens, strict=True))

    def record(self, request_ids, paths, logits, *, samples):
        for row, (rid, path, sample) in enumerate(zip(request_ids, paths, samples, strict=True)):
            if rid in self.skipped or rid in self.differences:
                continue
            expected = self.reference[rid]
            if rid not in self.prompt_lengths:
                self.prompt_lengths[rid] = len(path)
                if digest([self.tokens[slot] for slot in path]) != expected["prompt_sha256"]:
                    self.skipped.add(rid)
                    continue
            prompt_length = self.prompt_lengths[rid]
            index = len(path) - prompt_length
            hf_tokens = expected["token_ids"]
            if sample is None or not 0 <= index < len(hf_tokens):
                raise ValueError(f"Missing a same-prefix sampled readout for {rid}")
            observed, target = sample["token"], hf_tokens[index]
            if observed != target:
                prefix = tuple(self.tokens[slot] for slot in path)
                if (digest(prefix[:prompt_length]) != expected["prompt_sha256"]
                        or prefix[prompt_length:] != tuple(hf_tokens[:index])):
                    raise ValueError(f"First sampled disagreement did not use the HF prefix for {rid}")
                observed_logit, hf_logit = logits[row, [observed, target]].float().tolist()
                self.differences[rid] = dict(index=index, prefix_sha256=digest(prefix),
                                             sample=sample, hf_token=target,
                                             selected_logit=observed_logit, hf_token_logit=hf_logit)

    def verify(self, differences):
        expected = {rid: row["first_token_difference"] for rid, row in differences.items()
                    if row["first_token_difference"] is not None}
        if expected.keys() != self.differences.keys():
            raise ValueError("Sample evidence does not cover every same-prefix token disagreement")
        for rid, diff in expected.items():
            sample = self.differences[rid]
            if (sample["index"], sample["sample"]["token"], sample["hf_token"]) != (
                diff["index"], diff["actual"], diff["expected"],
            ):
                raise ValueError(f"Sample evidence disagrees with the completed output for {rid}")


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


def meets_batch_requirement(packet, batch):
    return (packet["max_forward_requests"] == batch and (batch == 1 or packet["mixed_forwards"] > 0)
            and 0 < packet["max_prefill_tokens"] <= PREFILL_TOKENS)


def compare_hf(arm, packet, tokens, hf_turns):
    if packet["turns"].keys() != hf_turns.keys() or tokens.keys() != hf_turns.keys():
        raise ValueError(f"HF and measured {arm} turn coverage differs")
    result = {}
    for rid, row in packet["turns"].items():
        expected = hf_turns[rid]
        input_differs = row["prompt_sha256"] != expected["prompt_sha256"]
        # Once first-turn outputs diverge, the follow-up is a different input.
        difference = None if input_differs else token_difference(tokens[rid], expected["token_ids"])
        stop_differs = row["stop"] != expected["stop"]
        if input_differs or difference is not None or stop_differs:
            result[rid] = dict(input_differs=input_differs, first_token_difference=difference,
                               stop_differs=stop_differs)
    return result


def run_ar_preflight(runtime, turns, requests, hf_turns, *, audit_sampling=False, **common):
    """Check the baseline with the same admission, prefill and decode as the pair."""
    executor = runtime.executor
    audit = FirstSampleAudit(hf_turns) if audit_sampling else None
    if audit is not None:
        if not hasattr(executor, "audit") or executor.audit is not None:
            raise ValueError("Sample audit requires an idle shared SGLang executor")
        executor.audit = audit
    try:
        packet, tokens = measure_arm(runtime, turns, requests, "ar", **common)
    finally:
        if audit is not None:
            executor.audit = None
    verdict = ar_verdict(packet, tokens, requests, hf_turns, runtime.max_active)
    if audit is not None:
        audit.verify(verdict["hf_differences"])
    return dict(**verdict, first_sample_disagreements=None if audit is None else audit.differences)


def ar_verdict(packet, tokens, requests, hf_turns, max_active):
    differences = compare_hf("ar", packet, tokens, hf_turns)
    batched = meets_batch_requirement(packet, max_active)
    layout = {key: packet[key] for key in AR_LAYOUT_FIELDS}
    return dict(status="mismatch" if differences else "ok" if batched else "insufficient_batch",
                complete_corpus=(len(requests), len(tokens)) == FULL_COUNTS,
                full_concurrency_observed=batched, independent_reference_verified=not differences,
                turn_count=len(tokens), hf_exact_turns=len(tokens) - len(differences),
                hf_differences=differences, layout=layout)


def compare_shared(results, tokens):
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
    return differences


def run_pair(runtime, turns, requests, repeat, *, depth, loopfill, history_mode, synchronize, hf_turns=None,
             clock=perf_counter, premeasured_ar=None, archive_outputs=False):
    order = ("ar", "loopfill") if repeat % 2 == 0 else ("loopfill", "ar")
    if premeasured_ar is not None and repeat != 0:
        raise ValueError("Only the first pair may reuse its just-measured AR")
    results, tokens = {}, {}
    for arm in order:
        if arm == "ar" and premeasured_ar is not None:
            results[arm], tokens[arm] = premeasured_ar
        else:
            results[arm], tokens[arm] = measure_arm(
                runtime, turns, requests, arm, depth=depth, loopfill=loopfill, history_mode=history_mode,
                synchronize=synchronize, clock=clock,
            )
    differences = compare_shared(results, tokens)
    full = (len(requests), len(results["ar"]["turns"])) == FULL_COUNTS
    batched = all(meets_batch_requirement(p, runtime.max_active) for p in results.values())
    hf_differences = None if hf_turns is None else {
        arm: compare_hf(arm, packet, tokens[arm], hf_turns) for arm, packet in results.items()
    }
    return dict(
        repeat=repeat, order=order, arms=results, complete_corpus=full, full_concurrency_observed=batched,
        shared_ar_match=not differences, differences=differences,
        independent_hf_match=None if hf_differences is None else not any(hf_differences.values()),
        hf_differences=hf_differences,
        shared_ar_throughput_ratio=None,
        **({"output_token_ids": tokens} if archive_outputs else {}),
    )


def finalize(report):
    if report.get("kind") in (DRIFT_KIND, FIRST_AR_KIND):
        raise ValueError("Raw numerical-drift data cannot publish a throughput ratio")
    pairs = report["pairs"]
    setup = report["setup"]
    if len(pairs) != setup["repeats"]:
        raise ValueError("Cannot finalize an incomplete SpecBench replay")
    hf_required = report.get("independent_reference_sha256") is not None
    paired64 = report.get("kind") == SINGLE_PASS_KIND
    if paired64 and (setup["repeats"] != 1 or hf_required or pairs[0]["repeat"] != 0
                     or tuple(pairs[0]["order"]) != ("ar", "loopfill")):
        raise ValueError("Invalid SGLang-only single-pass SpecBench replay")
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
            (paired64 or report["independent_reference_verified"]) and setup["conversations"] == FULL_COUNTS[0]
            and setup["batch"] in CONCURRENCY and setup["context"] >= PAPER_CONTEXT
            and (setup["dtype"], setup["temperature"], setup["max_new_tokens"], setup["prefill_chunk_tokens"])
            == ("bfloat16", 1, PAPER_TOKENS, PREFILL_TOKENS)
        )
    for pair in pairs:
        arms = pair["arms"]
        pair["shared_ar_throughput_ratio"] = (
            arms["ar"]["seconds"] / arms["loopfill"]["seconds"] if comparable else None
        )
    if paired64:
        report["shared_ar_throughput_ratio"] = (
            sum(p["arms"]["ar"]["seconds"] for p in pairs) /
            sum(p["arms"]["loopfill"]["seconds"] for p in pairs) if comparable else None
        )
    return report


def run_repeats(report, runtime, turns, requests, hf_turns, *, paper_full, save, save_first_ar=None, **common):
    """Fail fast for the full paper workload without dropping any passing repetitions."""
    repeats = report["setup"]["repeats"]
    collecting = report.get("kind") == DRIFT_KIND
    paired64 = report.get("kind") == SINGLE_PASS_KIND
    if paired64 and (not paper_full or len(requests) != FULL_COUNTS[0]
                     or hf_turns is not None or repeats != 1):
        raise ValueError("Single-pass requires one full paper SpecBench pair and no HF reference")
    if collecting and (not paper_full or report.get("diagnostic_only") is not True
                       or not report.get("independent_reference_sha256") or repeats < 1):
        raise ValueError("Drift collection requires the full paper workload and pinned independent reference")
    if save_first_ar is not None and not collecting:
        raise ValueError("Unpaired AR transcripts are for diagnostic collection only")
    if collecting:
        report["independent_reference_verified"] = False
    first_ar = None
    if paper_full and not paired64:
        if hf_turns is None or len(requests) != FULL_COUNTS[0]:
            raise ValueError("Full paper timing needs the complete independent reference")
        first_ar = measure_arm(runtime, turns, requests, "ar", **common)
        verdict = ar_verdict(*first_ar, requests, hf_turns, runtime.max_active)
        if not verdict["complete_corpus"]:
            raise ValueError("The first AR arm did not finish the full paper corpus")
        if save_first_ar is not None:
            packet, tokens = first_ar
            save_first_ar(dict(
                schema_version=1, kind=FIRST_AR_KIND, diagnostic_only=True, status="unpaired",
                setup=report["setup"], independent_reference_sha256=report["independent_reference_sha256"],
                turns={rid: {key: row[key] for key in TRANSCRIPT_FIELDS} for rid, row in packet["turns"].items()},
                output_token_ids=tokens, layout=verdict["layout"],
            ))
        if collecting and not verdict["full_concurrency_observed"]:
            report.update(status="insufficient_batch", rejected_stage="before_first_timed_loopfill_arm",
                          ar_preflight=verdict)
            save(report)
            return report
        if not collecting and verdict["status"] != "ok":
            report.pop("pairs")
            report["setup"].update(repeats=0, requested_repeats=repeats)
            report.update(verdict, kind="specbench_shared_ar_preflight", diagnostic_only=True,
                          audit_sampling=False, first_sample_disagreements=None,
                          rejected_stage="before_first_timed_loopfill_arm")
            save(report)
            return report
    for repeat in range(repeats):
        pair = run_pair(runtime, turns, requests, repeat, hf_turns=hf_turns,
                        premeasured_ar=first_ar if repeat == 0 else None, archive_outputs=collecting or paired64, **common)
        if paired64 and pair["shared_ar_match"]:
            pair["shared_output_token_ids"] = pair.pop("output_token_ids")["ar"]
        report["pairs"].append(pair)
        print(f"repeat {repeat + 1}/{repeats}: {len(pair['differences'])} turn differences", flush=True)
        if collecting:
            if not pair["complete_corpus"] or not pair["full_concurrency_observed"] or not pair["shared_ar_match"]:
                report.update(status="method_disagreement" if not pair["shared_ar_match"] else "insufficient_batch",
                              rejected_stage="paired_run", first_rejected_repeat=repeat)
                save(report)
                return report
            if repeat == repeats - 1:
                report["status"] = "collected"
            save(report)
            continue
        hf_mismatch = not paired64 and pair["independent_hf_match"] is not True
        if paper_full and (not pair["shared_ar_match"] or hf_mismatch
                           or not pair["complete_corpus"] or not pair["full_concurrency_observed"]):
            report.update(status="mismatch" if not pair["shared_ar_match"] or hf_mismatch else "insufficient_batch",
                          rejected_stage="paired_run", first_rejected_repeat=repeat)
            save(report)
            return report
        save(report)
    if not collecting:
        save(finalize(report))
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
    parser.add_argument("--repeats", type=int, help="Archived repetition count (legacy default 3)")
    parser.add_argument("--warmup", type=int, default=1, help="Conversations per arm before measuring")
    parser.add_argument("--mem-fraction", type=float)
    parser.add_argument("--kv-logical-slots", type=int,
                        help="Cap total live KV in a shared single-pass run at the requested concurrency")
    parser.add_argument("--hf-reference", type=Path)
    parser.add_argument("--hf-reference-sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ar-preflight", action="store_true", help="Check shared AR once without publishing timing")
    mode.add_argument("--collect-numeric-drift", action="store_true",
                      help="Collect full paper pairs despite HF drift; never publish ratios")
    mode.add_argument("--single-pass", "--paired64", dest="paired64", action="store_true",
                      help="One timed paper workload pair, SGLang AR only (full-paper default)")
    mode.add_argument("--legacy-repeats", action="store_true",
                      help="Explicitly opt into the archived reference and repetition protocol")
    parser.add_argument("--audit-sampling", action="store_true",
                        help="In sampled AR preflight, record the first same-prefix CDF disagreement per turn")
    parser.add_argument("--fixed-cdf", action="store_true",
                        help="Use the same integer-accumulated inverse CDF in both sampled SGLang arms")
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    try:
        resolve_input_profile(args)
    except ValueError as error:
        parser.error(str(error))
    paper_full = args.profile == PAPER_THROUGHPUT and args.limit is None
    archived = args.legacy_repeats or args.collect_numeric_drift or args.ar_preflight
    if args.fixed_cdf and (archived or not args.temperature):
        parser.error("--fixed-cdf requires a sampled SGLang-only pair")
    if not archived and (args.hf_reference is not None or args.hf_reference_sha256 is not None
                         or args.repeats is not None):
        parser.error("HF references and repeat overrides require an explicit legacy or diagnostic mode")
    args.paired64 = args.paired64 or (paper_full and not archived)
    if args.paired64 and (args.profile != PAPER_THROUGHPUT or args.limit is not None
                          or args.hf_reference is not None or args.hf_reference_sha256 is not None
                          or args.repeats is not None):
        parser.error("Single-pass requires the full paper workload, no HF reference, and owns the timing budget")
    if args.repeats is None:
        args.repeats = 3 if args.legacy_repeats or args.collect_numeric_drift else 1
    if not args.paired64 and args.profile == PAPER_THROUGHPUT and args.limit is None and args.hf_reference is None:
        parser.error("A full LoopFill paper-workload run requires an independent HF reference")
    if args.ar_preflight and args.hf_reference is None:
        parser.error("AR preflight requires an independent HF reference")
    if args.collect_numeric_drift and (args.profile != PAPER_THROUGHPUT or args.limit is not None
                                       or args.hf_reference is None):
        parser.error("Numerical-drift collection requires the full LoopFill paper workload and its HF reference")
    if args.audit_sampling and (not args.ar_preflight or not args.temperature):
        parser.error("Sampling audit requires sampled AR preflight")
    first_ar_path = (args.output.with_name(args.output.name + ".first-ar.json.gz")
                     if args.collect_numeric_drift else None)
    huginn = args.model == "huginn-3.5b"
    if (args.output.exists() or (first_ar_path is not None and first_ar_path.exists())
            or (args.huginn_backend_root is not None) != huginn
            or huginn and args.dtype != "bfloat16" or args.repeats < 1 or args.nodes < 0
            or args.warmup < 0 or args.warmup > FULL_COUNTS[0]
            or args.limit is not None and not args.batch <= args.limit < FULL_COUNTS[0]
            or (args.hf_reference is None) != (args.hf_reference_sha256 is None)
            or args.mem_fraction is not None and not (math.isfinite(args.mem_fraction) and 0 < args.mem_fraction < 1)):
        parser.error("Invalid replay options or existing output")
    if args.kv_logical_slots is not None and not args.paired64:
        parser.error("--kv-logical-slots requires the full single-pass SpecBench workload")
    try:
        args.arena = specbench_arena(args.batch, args.context, args.nodes, args.kv_logical_slots)
    except ValueError as error:
        parser.error(str(error))

    progress = dict(stage="setup")
    try:
        return execute(args, first_ar_path, progress)
    except (RuntimeError, ValueError) as error:
        line = format_exception_only(type(error), error)[0].split("\n", 1)[0]
        if failure := memory_failure(line):
            report = progress.get("report", dict(
                schema_version=1, kind=SINGLE_PASS_KIND if args.paired64 else "specbench_shared_run_failure",
                setup=progress.get("setup", dict(model=args.model, batch=args.batch, profile=args.profile,
                                                 dtype=args.dtype)),
                pairs=[],
            ))
            write_json(args.output, dict(report, status="failed", failure=dict(failure, stage=progress["stage"]),
                                         shared_ar_throughput_ratio=None))
        raise


def execute(args, first_ar_path, progress):
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin exactly one physical GPU")
    protocol = FIXED_CDF_PROTOCOL if args.fixed_cdf else SAMPLING_PROTOCOL
    model, turns, requests, setup = load_inputs(args, sampling_protocol=protocol)
    hf_turns = None
    if args.hf_reference is not None:
        hf_turns = load_verified_reference(args.hf_reference, args.hf_reference_sha256, setup, turns, requests)
    if not args.ar_preflight and args.warmup > len(requests):
        raise ValueError("Warmup exceeds the replay request count")
    rows, capacity = (args.arena[key] for key in ("mapping_rows", "logical_kv_slots"))
    device = torch.cuda.get_device_properties(0)
    progress["setup"] = dict(setup, batch=args.batch, gpu=device.name, gpu_uuid=str(device.uuid),
                             memory_fraction=args.mem_fraction, **args.arena)
    executor, backend_hash = load_executor(args, model, capacity, rows)
    depth = setup["target_depth"]
    runtime = Runtime(executor, args.batch, rows)
    loopfill = dict(indexed=True, nodes=args.nodes, topk=2, suffix_budget=4, scale=0.7, requery=True)
    common = dict(depth=depth, loopfill=loopfill, history_mode=args.history, synchronize=torch.cuda.synchronize)
    report = dict(
        schema_version=1, kind="specbench_shared_continuous_pair", independent_reference_verified=False,
        independent_reference_sha256=args.hf_reference_sha256,
        measurement_scope="shared_sglang",
        setup=dict(
            setup, batch=args.batch, deterministic=args.deterministic, prefix_cache=False, cuda_graph=False,
            prefill_chunk_tokens=PREFILL_TOKENS, repeats=0 if args.ar_preflight else args.repeats,
            warmup=0 if args.ar_preflight else args.warmup,
            history=args.history, loopfill=loopfill, host=socket.gethostname(),
            gpu=device.name, gpu_uuid=str(device.uuid), backend_sha256=backend_hash,
            git_commit=git_revision(ROOT), driver_sha256=sha256_file(Path(__file__)),
            runtime={pkg: version(pkg) for pkg in ("sglang", "torch", "triton")},
            memory_fraction=args.mem_fraction, **args.arena,
            admission="closed_loop_followups_first", stop="tokenizer_eos_or_max_new_tokens",
        ),
        pairs=[], status="running",
    )
    if args.collect_numeric_drift:
        report.update(kind=DRIFT_KIND, diagnostic_only=True)
    if args.paired64:
        report.update(kind=SINGLE_PASS_KIND, shared_ar_throughput_ratio=None)
    progress["report"] = report
    if args.ar_preflight:
        progress["stage"] = "ar_preflight"
        result = run_ar_preflight(runtime, turns, requests, hf_turns, audit_sampling=args.audit_sampling, **common)
        report.pop("pairs")
        report.update(result, kind="specbench_shared_ar_preflight", diagnostic_only=True,
                      audit_sampling=args.audit_sampling)
        write_json(args.output, report)
        print(f"{result['status']}: shared AR matches {result['hf_exact_turns']}/{result['turn_count']} HF turns",
              flush=True)
        return 0 if report["status"] == "ok" else 1
    if args.warmup:
        for arm in ("ar", "loopfill"):
            progress["stage"] = f"warmup_{arm}"
            measure_arm(runtime, turns, requests[:args.warmup], arm, **common)
    progress["stage"] = "timing"
    write_json(args.output, report)
    run_repeats(report, runtime, turns, requests, hf_turns,
                paper_full=args.profile == PAPER_THROUGHPUT and args.limit is None,
                save=lambda current: write_json(args.output, current),
                save_first_ar=None if first_ar_path is None else lambda data: write_json(first_ar_path, data),
                **common)
    return 0 if report["status"] in ("ok", "collected") else 1


if __name__ == "__main__":
    raise SystemExit(main())
