"""Replay selected same-prefix sampling disagreements in the original SpecBench queue."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import socket
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import ROOT, digest, git_revision, project_path, write_json
from bench.recurrent.matrix import sha256_file
from bench.recurrent.runtime import Runtime
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, SAMPLING_PROTOCOL, SampleDraw, select_tokens
from scripts import run_specbench_shared as shared_runner
from scripts.audit_specbench_drift import audit_pair, select_input_only_witnesses
from scripts.replay_specbench_hf_sampling import pinned_artifact, replay_cases
from scripts.run_specbench_hf import add_input_arguments, load_inputs, resolve_input_profile, sample_one, verify_reference
from scripts.specbench_commit_trace import CommitTrace


class _Captured(Exception):
    pass


class _SelectedTurnsCompleted(Exception):
    pass


class TargetedSampleAudit(shared_runner.FirstSampleAudit):
    def __init__(self, reference, examples):
        super().__init__(reference)
        self.examples = {request.request_id: (request, expected, actual, prefix)
                         for request, expected, actual, prefix, _ in examples}
        self.traces = {}
        self.max_readout_requests = 0

    def record(self, request_ids, paths, logits, *, samples):
        self.max_readout_requests = max(self.max_readout_requests, len(set(request_ids)))
        selected = [i for i, rid in enumerate(request_ids) if rid in self.examples and rid not in self.traces]
        if not selected:
            return
        ids = [request_ids[i] for i in selected]
        super().record(ids, [paths[i] for i in selected], logits[selected], samples=[samples[i] for i in selected])
        for i, rid in zip(selected, ids, strict=True):
            request, expected, actual, prefix = self.examples[rid]
            row = self.differences.get(rid)
            if row is None:
                if rid in self.skipped or len(paths[i]) - len(request.prompt) >= len(expected) - 1:
                    raise ValueError(f"Archived shared sampling disagreement no longer reproduces: {rid}")
                continue
            draw = request.sampling.draw(row["index"])
            sample = row["sample"]
            if (row["index"], row["prefix_sha256"], sample["token"], row["hf_token"],
                    sample["temperature"], sample["uniform"]) != (
                len(expected) - 1, prefix, actual, expected[-1], draw.temperature, draw.uniform,
            ):
                raise ValueError(f"Archived shared sampling disagreement no longer reproduces: {rid}")
            self.traces[rid] = dict(row, readout_requests=list(request_ids),
                                    independent_sampler_on_shared_logits=int(sample_one(logits[i:i + 1], draw)))
        if self.examples.keys() == self.traces.keys():
            raise _Captured


def capture(runtime, turns, requests, reference, examples, *, setup, synchronize):
    executor = runtime.executor
    if not hasattr(executor, "audit") or executor.audit is not None:
        raise ValueError("Sample replay requires an idle shared executor")
    common = dict(depth=setup["target_depth"], loopfill=setup["loopfill"], history_mode=setup["history"],
                  synchronize=synchronize)
    if setup["warmup"]:
        for arm in ("ar", "loopfill"):
            shared_runner.measure_arm(runtime, turns, requests[:setup["warmup"]], arm, **common)
    audit = TargetedSampleAudit(reference, examples)
    executor.audit = audit
    try:
        shared_runner.measure_arm(runtime, turns, requests, "ar", **common)
    except _Captured:
        synchronize()
        if audit.max_readout_requests != setup["batch"]:
            raise ValueError("Replay stopped before an actual full-batch target readout")
        return audit.traces
    finally:
        executor.audit = None
    raise ValueError("Shared AR completed without replaying the selected disagreements")


def select_examples(shared, reference, ref_sha, turns, requests, request_ids, *, allow_later_turns=False):
    is_preflight = (
        shared["kind"], shared.get("complete_corpus"), shared.get("rejected_stage")
    ) == (
        "specbench_shared_ar_preflight", True, "before_first_timed_loopfill_arm",
    )
    if not is_preflight and shared["kind"] not in (shared_runner.DRIFT_KIND, shared_runner.FIRST_AR_KIND):
        raise ValueError("Expected a full-corpus shared AR admission, transcript or diagnostic pair")
    cases = {case[0].request_id: case for case in replay_cases(shared, reference, ref_sha, turns, requests, 0)}
    initial_ids = {request.request_id for request in requests[:shared["setup"]["batch"]]}
    eligible = cases.keys() if allow_later_turns else cases.keys() & initial_ids
    if len(set(request_ids)) != len(request_ids) or not set(request_ids) <= eligible:
        scope = "the original queue" if allow_later_turns else "the initial request batch"
        raise ValueError(f"Choose unique same-prefix disagreements from {scope}")
    return [cases[rid] for rid in request_ids]


def select_method_witnesses(shared, reference, ref_sha, turns, requests, request_ids, repeat):
    if (shared.get("kind") != shared_runner.DRIFT_KIND or shared.get("diagnostic_only") is not True
            or shared.get("schema_version") != 1 or shared.get("status") != "method_disagreement"
            or shared.get("independent_reference_sha256") != ref_sha
            or any(shared["setup"].get(k) != v for k, v in reference["setup"].items())
            or type(repeat) is not int or not 0 <= repeat < len(shared["pairs"])
            or repeat != len(shared["pairs"]) - 1):
        raise ValueError("Expected the terminal full SpecBench pair with method disagreement")
    pair = shared["pairs"][repeat]
    inspected = audit_pair(pair, repeat, turns, requests, reference["turns"], shared["setup"]["batch"],
                           history_mode=shared["setup"]["history"])
    if not inspected["complete_corpus"] or not inspected["full_concurrency_observed"]:
        raise ValueError("Method replay requires the full corpus and real batch")
    choices = {row["request_id"]: row for row in inspected["witnesses"]
               if row["comparison"] == "loopfill_vs_shared_ar" and "sample_draw" in row}
    if not request_ids or len(set(request_ids)) != len(request_ids) or not set(request_ids) <= choices.keys():
        raise ValueError("Choose unique same-prefix sampled method disagreements")
    return pair, {rid: choices[rid] for rid in request_ids}


class MethodSampleAudit:
    def __init__(self, witnesses, *, commit_executor=None, trace_tensors=False):
        self.witnesses = witnesses
        self.tokens = {}
        self.traces = {rid: [] for rid in witnesses}
        self.max_readout_requests = 0
        self.commit = (CommitTrace(commit_executor, self, trace_tensors=trace_tensors)
                       if commit_executor is not None else None)

    def write(self, slots, tokens):
        self.tokens.update(zip(slots, tokens, strict=True))

    def record(self, request_ids, paths, logits, *, samples):
        import torch

        self.max_readout_requests = max(self.max_readout_requests, len(set(request_ids)))
        for index, (rid, path, sample) in enumerate(zip(request_ids, paths, samples, strict=True)):
            witness = self.witnesses.get(rid)
            if witness is None or len(path) != witness["prefix_tokens"]:
                continue
            prefix = tuple(self.tokens[slot] for slot in path)
            if digest(prefix) != witness["prefix_sha256"]:
                continue
            draw = SampleDraw(**witness["sample_draw"])
            if (sample is None or (sample["temperature"], sample["uniform"]) != (draw.temperature, draw.uniform)
                    or not sample["lower_mass"] <= sample["target_mass"] < sample["upper_mass"] <= sample["total_mass"]):
                raise ValueError(f"Readout did not use the archived position draw: {rid}")
            scores = logits[index:index + 1]
            host = scores.detach().cpu().contiguous()
            single = select_tokens(scores, [draw]) if draw.protocol == FIXED_CDF_PROTOCOL else sample_one(scores, draw)
            row = dict(
                sample=sample, readout_requests=list(request_ids),
                logits_sha256=sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest(),
                independent_sampler_token=int(single),
                token_logits={str(token): float(host[0, token]) for token in (witness["actual"], witness["expected"])},
            )
            if self.commit is not None:
                row["lane"] = self.commit.bind(rid, index, request_ids, path)
            self.traces[rid].append(row)


class _CompletionPrefixRuntime:
    """Drive the original queue and stop only after verified emitted outputs."""

    def __init__(self, runtime, turns, outputs, selected):
        self.runtime, self.executor = runtime, runtime.executor
        self.remaining = iter(turns.items())
        self.outputs = outputs
        self.selected = set(selected)
        self.completed = []

    def run(self, requests, policy, *, on_complete, **kwargs):
        def checked_finish(request, result):
            rid = request.request_id
            expected, row = next(self.remaining, (None, None))
            if (rid != expected or tuple(result.tokens) != tuple(self.outputs[rid])
                    or digest(request.prompt) != row["prompt_sha256"] or result.stop != row["stop"]):
                raise ValueError(f"Archived completion prefix no longer reproduces: {rid}")
            on_complete(request, result)
            self.completed.append(rid)
            self.selected.discard(rid)
            if not self.selected:
                raise _SelectedTurnsCompleted

        return self.runtime.run(requests, policy, on_complete=checked_finish, **kwargs)


def capture_method(runtime, turns, requests, pair, witnesses, *, setup, synchronize, completion_prefix=None,
                   trace_commits=False, trace_tensors=False):
    executor = runtime.executor
    if not hasattr(executor, "audit") or executor.audit is not None:
        raise ValueError("Sample replay requires an idle shared executor")
    common = dict(depth=setup["target_depth"], loopfill=setup["loopfill"], history_mode=setup["history"],
                  synchronize=synchronize)
    if setup["warmup"]:
        for arm in ("ar", "loopfill"):
            shared_runner.measure_arm(runtime, turns, requests[:setup["warmup"]], arm, **common)
    traces = {rid: dict(witness=witness) for rid, witness in witnesses.items()}
    for arm in pair["order"]:
        audit = MethodSampleAudit(witnesses, commit_executor=executor if trace_commits else None,
                                  trace_tensors=trace_tensors)
        original = pair["arms"][arm]
        archived = pair["output_token_ids"][arm]
        driver = runtime if completion_prefix is None else _CompletionPrefixRuntime(
            runtime, original["turns"], archived, witnesses,
        )
        executor.audit = audit
        try:
            with audit.commit.attach() if audit.commit is not None else nullcontext():
                packet, tokens = shared_runner.measure_arm(driver, turns, requests, arm, **common)
        except _SelectedTurnsCompleted:
            if completion_prefix is None:
                raise
            synchronize()
            if (driver.selected or audit.max_readout_requests != setup["batch"]
                    or any(not rows for rows in audit.traces.values())):
                raise ValueError("Completion prefix lacks selected target readouts or a full-batch readout")
            completion_prefix[arm] = dict(
                verified_turns=len(driver.completed), last_completed=driver.completed[-1],
                completion_order_sha256=digest(driver.completed), max_readout_requests=audit.max_readout_requests,
            )
            # Each selected turn's actual completed output was already checked against these bytes.
            tokens = archived
        else:
            if completion_prefix is not None:
                raise ValueError(f"Replay completed without observing all selected turns: {arm}")
            if (tokens.keys() != archived.keys() or any(tuple(tokens[rid]) != tuple(archived[rid]) for rid in tokens)
                    or list(packet["turns"]) != list(original["turns"])
                    or packet["final_history"] != original["final_history"]
                    or any(row["prompt_sha256"] != original["turns"][rid]["prompt_sha256"]
                           for rid, row in packet["turns"].items())
                    or not shared_runner.meets_batch_requirement(packet, setup["batch"])):
                raise ValueError(f"Archived full-batch transcript or history no longer reproduces: {arm}")
        finally:
            executor.audit = None
        for rid, witness in witnesses.items():
            emitted = tokens[rid][witness["index"]]
            reads = audit.traces[rid]
            commit = None if audit.commit is None else audit.commit.receipt(rid, reads, emitted)
            emitted_reads = reads if commit is None else [reads[commit["readout_index"]]]
            traces[rid][arm] = dict(emitted=emitted, target_readouts=reads, emitted_with_expected_draw=any(
                row["independent_sampler_token"] == row["sample"]["token"] == emitted for row in emitted_reads
            ), **({"committed_readout": commit} if commit is not None else {}))
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--hf-reference", type=Path)
    parser.add_argument("--hf-reference-sha256")
    parser.add_argument("--method-only", action="store_true", help="Replay shared AR vs. LoopFill without HF outputs")
    parser.add_argument("--shared-report", type=Path, required=True)
    parser.add_argument("--shared-report-sha256", required=True)
    parser.add_argument("--request-id", nargs="+", required=True)
    parser.add_argument("--comparison", choices=("shared_ar_vs_hf", "loopfill_vs_shared_ar"), default="shared_ar_vs_hf")
    parser.add_argument("--allow-later-turns", action="store_true",
                        help="Select later admissions or unchanged-input follow-ups; still replay the original queue")
    parser.add_argument("--through-selected-turns", action="store_true",
                        help="For method replay, stop each arm after the selected turns complete and verify the prefix only")
    parser.add_argument("--trace-commits", action="store_true",
                        help="Bind sampled decode readouts to committed nodes and staged Ouro KV routes")
    parser.add_argument("--trace-tensors", action="store_true",
                        help="Also fingerprint the final recurrent inputs, outputs and causal KV values")
    parser.add_argument("--huginn-backend-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--output", type=project_path)
    args = parser.parse_args()
    method_replay = args.comparison == "loopfill_vs_shared_ar"
    if ((args.method_only and not method_replay)
            or any((value is None) != args.method_only for value in (args.hf_reference, args.hf_reference_sha256))):
        parser.error("Use --method-only with --comparison loopfill_vs_shared_ar, or supply both HF reference options")
    resolve_input_profile(args)
    if (not args.temperature or args.limit is not None or (args.huginn_backend_root is not None)
            != (args.model == "huginn-3.5b") or (args.output is not None and args.output.exists())):
        parser.error("Expected the full sampled replay, matching model backend options and a new output")
    shared = pinned_artifact(args.shared_report, args.shared_report_sha256)
    archived = shared["setup"]
    protocol = archived["sampling_protocol"] if args.method_only else SAMPLING_PROTOCOL
    model, turns, requests, setup = load_inputs(args, sampling_protocol=protocol)
    reference = None
    if not args.method_only:
        reference = pinned_artifact(args.hf_reference, args.hf_reference_sha256)
        verify_reference(reference, setup, turns, requests)
    if args.through_selected_turns and not method_replay:
        parser.error("--through-selected-turns requires --comparison loopfill_vs_shared_ar")
    if args.trace_commits and not args.through_selected_turns:
        parser.error("--trace-commits requires --through-selected-turns")
    if args.trace_tensors and not args.trace_commits:
        parser.error("--trace-tensors requires --trace-commits")
    if method_replay:
        if args.method_only:
            pair, witnesses = select_input_only_witnesses(shared, setup, turns, requests, args.request_id)
        else:
            pair, witnesses = select_method_witnesses(shared, reference, args.hf_reference_sha256, turns, requests,
                                                     args.request_id, 0)
        if args.trace_commits and archived["model"] == "huginn-3.5b":
            parser.error("Committed KV tracing requires the sampled Ouro executor")
        if args.trace_commits and any(w["index"] <= 0 for w in witnesses.values()):
            parser.error("--trace-commits requires decode witnesses")
    else:
        examples = select_examples(shared, reference, args.hf_reference_sha256, turns, requests, args.request_id,
                                   allow_later_turns=args.allow_later_turns)
    if not (args.method_only and args.plan_only) and (archived["git_commit"] != git_revision(ROOT)
            or archived["driver_sha256"] != sha256_file(Path(shared_runner.__file__))
            or archived["runtime"] != {pkg: version(pkg) for pkg in ("sglang", "torch", "triton")}
            or archived["host"] != socket.gethostname()
            or archived["prefill_chunk_tokens"] != shared_runner.PREFILL_TOKENS
            or archived["prefix_cache"] or archived["cuda_graph"]
            or archived["admission"] != "closed_loop_followups_first"):
        raise ValueError("Use the original shared AR execution snapshot, host and runtime")
    if method_replay:
        for rid, row in witnesses.items():
            print(f"{rid}: index={row['index']} AR={row['expected']} LoopFill={row['actual']} "
                  f"prefix={row['prefix_sha256']}", flush=True)
    else:
        for request, expected, actual, prefix, _ in examples:
            print(f"{request.request_id}: index={len(expected) - 1} HF={expected[-1]} shared={actual} prefix={prefix}",
                  flush=True)
    if args.plan_only:
        return

    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin the one original shared AR GPU")
    device = torch.cuda.get_device_properties(0)
    if (str(device.uuid), device.name) != (archived["gpu_uuid"], archived["gpu"]):
        raise ValueError("Pin the one original shared AR GPU")
    args.deterministic, args.mem_fraction = archived["deterministic"], archived["memory_fraction"]
    completion_prefix = {} if args.through_selected_turns else None
    with torch.inference_mode():
        executor, backend_sha = shared_runner.load_executor(
            args, model, archived["logical_kv_slots"], archived["mapping_rows"],
        )
        if backend_sha != archived["backend_sha256"]:
            raise ValueError("Shared model backend differs from the original AR run")
        runtime = Runtime(executor, archived["batch"], archived["mapping_rows"])
        if method_replay:
            traces = capture_method(runtime, turns, requests, pair, witnesses, setup=archived,
                                    synchronize=torch.cuda.synchronize, completion_prefix=completion_prefix,
                                    trace_commits=args.trace_commits, trace_tensors=args.trace_tensors)
        else:
            traces = capture(runtime, turns, requests, reference["turns"], examples,
                             setup=archived, synchronize=torch.cuda.synchronize)
    write_json(args.output, dict(
        schema_version=3 if args.trace_tensors else 2 if args.trace_commits else 1,
        kind="specbench_method_sampling_replay" if method_replay
        else "specbench_shared_ar_sampling_replay", diagnostic_only=True, status="ok",
        shared_report_sha256=args.shared_report_sha256,
        independent_reference_sha256=shared["independent_reference_sha256"] if args.method_only
        else args.hf_reference_sha256,
        driver_sha256=sha256_file(Path(__file__)), setup=archived, traces=traces,
        **({"completion_prefix": completion_prefix} if completion_prefix is not None else {}),
    ))


if __name__ == "__main__":
    main()
