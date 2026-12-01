"""Reproduce an archived Huginn shared-AR witness with the original native runner."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import socket
import sys
from unittest.mock import patch
from uuid import UUID

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, ROOT, decode_json_bytes, digest, git_revision, project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.benchmark import run_arm, token_difference
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE, historical_records, sha256_file
from bench.recurrent.runtime import Request, Runtime
from scripts.audit_a800_drift_collection import audit
from scripts.run_shared_a800_cell import verify_preflight_upstream, verify_upstream


def gpu_uuid(value):
    return str(UUID(str(value).removeprefix("GPU-")))


def plan_witness(timing, timing_sha, cases, records, config, case_index=None, row=None, *, witness_id=None):
    return witness_planner(timing, timing_sha, cases, records, config)(case_index, row, witness_id=witness_id)


def witness_planner(timing, timing_sha, cases, records, config):
    """Validate the sealed timing once and resolve distinct request-row witnesses."""
    setup = timing["setup"]
    if (setup["model"], setup["target_depth"], setup["initial_state"]) != (
        "huginn-3.5b", HUGINN_DEPTH, HUGINN_INITIAL_STATE,
    ) or setup.get("audit_target_logits") or setup.get("prefill_chunk_tokens") is not None:
        raise ValueError("Expected a fixed-batch native Huginn timing artifact")
    report = audit(timing, cases, records, config["speculative_methods"], config["datasets"])
    work = report["attribution_worklist"]
    by_id = {w["witness_id"]: w for w in work["pending"] if w["comparison"] == "shared_ar_vs_hf"}
    by_row = {(w["case_index"], w["request_row"]): w for w in by_id.values()}
    unstable_cases = {w["case_index"] for w in work["multiple_ar_outcomes"]}
    stride = setup["repeats"] * len(setup["methods"])

    def plan(case_index=None, row=None, *, witness_id=None):
        if witness_id is not None:
            if case_index is not None or row is not None:
                raise ValueError("Select a witness ID or case and row, not both")
            witness = by_id.get(witness_id)
            if witness is None:
                raise ValueError("Choose a shared-AR versus HF witness from this timing artifact")
            case_index, row = witness["case_index"], witness["request_row"]
        else:
            row = 0 if row is None else row
        if (type(case_index) is not int or type(row) is not int
                or not 0 <= case_index < report["completed_cases"] or not 0 <= row < setup["batch"]):
            raise ValueError("Choose a request row from an already sealed case")
        if witness_id is None:
            if case_index in unstable_cases:
                raise ValueError("Shared AR has multiple outcomes in this case; select an explicit witness ID")
            witness = by_row.get((case_index, row))
        if witness is None:
            raise ValueError("The selected shared AR request has no first HF difference")
        offset = case_index * stride
        pair_keys = {(p["method"], p["repeat"]) for p in witness["pairs"]}
        pairs = [p for p in timing["pairs"][offset:offset + stride] if (p["method"], p["repeat"]) in pair_keys]
        return dict(
            schema_version=1, kind="huginn_shared_ar_witness_plan", diagnostic_only=True,
            timing_sha256=timing_sha, settings_sha256=work["settings_sha256"], witness_id=witness["witness_id"],
            execution_source_sha256=report["execution_source_sha256"], gpu_uuid=setup["gpu_uuid"],
            case_index=case_index, samples=list(cases[case_index]), request_row=row, difference=witness["difference"],
            ar_output_sha256=witness["ar_output_sha256"], archived_pairs=len(pairs),
            shared_ar_matching_pairs=sum(p["shared_ar_match"] for p in pairs),
        )

    return plan


class WitnessReadout:
    """Observe the existing KV write and coda route without setting executor.audit."""

    def __init__(self, executor, request, difference, *, share_prompt_kv, verify_token=True):
        self.executor, self.request, self.witness = executor, request, difference
        self.share_prompt_kv = share_prompt_kv
        self.verify_token = verify_token
        self.tokens, self.coda_paths = {}, {}
        self.prefill_paths = ()
        self.result = None
        self.logits = None

    def observe(self, slots, physical_slots, logits):
        if len(slots) != self.witness["prefix_tokens"]:
            return
        if self.result is not None or len(set(slots)) != len(slots) or len(set(physical_slots)) != len(slots):
            raise ValueError("Ambiguous witness readout or aliased causal KV route")
        prefix = tuple(self.tokens[slot] for slot in slots)
        token = int(logits.argmax())
        if digest(prefix) != self.witness["prefix_sha256"] or (self.verify_token and token != self.witness["actual"]):
            raise ValueError("Native readout did not reproduce the archived causal prefix and token")
        self.logits = logits.detach().cpu().contiguous()
        self.result = dict(prefix_sha256=digest(prefix), prefix_tokens=len(prefix), actual=token,
                           physical_slots=list(physical_slots), logits_dtype=str(logits.dtype))

    @contextmanager
    def install(self):
        ex = self.executor
        prefill, readout, coda = ex._prefill_selected, ex._readout_selected, ex.bridge.coda
        prompt_writes, decode_writes = ex._audit_prompt_writes, ex._audit_decode_writes
        rid = self.request.request_id

        def write_prompt(prompts, prefixes):
            for prompt, path in zip(prompts, prefixes, strict=True):
                self.tokens.update(zip(path[-len(prompt):], prompt, strict=True))
            return prompt_writes(prompts, prefixes)

        def write_decode(lanes, states):
            self.tokens.update((state.slot, lane.token) for lane, state in zip(lanes, states, strict=True))
            return decode_writes(lanes, states)

        def observe_prefill(logits, batch, indices):
            if self.witness["index"] == 0:
                for i in indices:
                    req = batch[i].request
                    if req.request_id != rid and not (self.share_prompt_kv and req.prompt == self.request.prompt):
                        continue
                    slots = ex.sequences[req.request_id].prefix
                    timeline = ex.request_coda_groups[req.request_id][ex.depth]
                    physical = ex._phys(timeline * ex.capacity + slot for slot in slots)
                    if self.prefill_paths[i] != physical:
                        raise ValueError("Target readout does not follow the actual prefill coda KV path")
                    self.observe(slots, physical, logits[i])
            return prefill(logits, batch, indices)

        def observe_coda(hidden, *, rows=None, batch=None):
            if rows is not None:
                self.coda_paths = {row.request_id: tuple(row.kv_path) for row in rows}
            elif self.witness["index"] == 0:
                if any(batch.extend_prefix_lens_cpu):
                    raise ValueError("AR witness expects unchunked prompt KV")
                locations = batch.out_cache_loc.tolist()
                paths = []
                for length in batch.extend_seq_lens_cpu:
                    paths.append(tuple(locations[:length]))
                    locations = locations[length:]
                if locations:
                    raise ValueError("Prefill coda wrote an unexpected number of tokens")
                self.prefill_paths = tuple(paths)
            return coda(hidden, rows=rows, batch=batch)

        def observe_decode(logits, lanes, routes, indices):
            if self.witness["index"] > 0:
                for row, lane in enumerate(lanes):
                    if lane.key[0] != rid or lane.position + 1 != self.witness["prefix_tokens"]:
                        continue
                    prefix, suffix = routes[indices[row]]
                    slots = (*prefix, *suffix)
                    timeline = ex.request_coda_groups[rid][ex.depth]
                    physical = ex._phys(timeline * ex.capacity + slot for slot in slots)
                    if self.coda_paths.get(rid) != physical:
                        raise ValueError("Target readout does not follow the actual coda KV path")
                    self.observe(slots, physical, logits[row])
            return readout(logits, lanes, routes, indices)

        with ExitStack() as hooks:
            for obj, method, callback in (
                (ex, "_prefill_selected", observe_prefill), (ex, "_readout_selected", observe_decode),
                (ex, "_audit_prompt_writes", write_prompt), (ex, "_audit_decode_writes", write_decode),
                (ex.bridge, "coda", observe_coda),
            ):
                hooks.enter_context(patch.object(obj, method, callback))
            yield


class WitnessPrefixRuntime(Runtime):
    """Stop fixed-batch AR after committing the witness, without changing requests."""

    def __init__(self, executor, max_active, max_rows, witness_index):
        super().__init__(executor, max_active, max_rows)
        self.output_tokens = witness_index + 1

    def run(self, requests, make_policy, **kwargs):
        if (len(requests) != self.max_active or self.output_tokens < 2
                or any(r.arrival_tick or r.eos_ids or r.sampling is not None or
                       r.max_new_tokens < self.output_tokens for r in requests)):
            raise ValueError("Witness termination requires a fixed greedy batch reaching the decode step")

        def make_truncated_policy(request):
            policy = make_policy(request)
            if policy.draft_depths:
                raise ValueError("Witness termination only supports full-depth AR")
            step = policy.step

            def step_until_witness(lanes, readouts):
                retention = step(lanes, readouts)
                if len(policy.output) == self.output_tokens and policy.stop is None:
                    policy.stop = "diagnostic_witness"
                return retention

            policy.step = step_until_witness
            return policy

        return super().run(requests, make_truncated_policy, **kwargs)


def validate_replay_inputs(args, setup):
    from bench.recurrent.sglang_huginn import verify_huginn_backend

    source = {p.name: sha256_file(p) for p in (ROOT / "bench/recurrent").glob("*.py")}
    if (source != setup["code_sha256"] or git_revision(ROOT) != setup["git_commit"]
            or socket.gethostname() != setup["host"]
            or {pkg: version(pkg) for pkg in setup["runtime"]} != setup["runtime"]):
        raise ValueError("Use the exact archived execution snapshot, host and runtime")
    upstream = verify_upstream(True)
    verify_preflight_upstream(setup["git_commit"], upstream)
    path = args.assets / "models" / MODELS[setup["model"]]
    manifest = read_json(path / "benchmark_manifest.json")
    if (manifest["weights_verified"] is not True
            or manifest["manifest_sha256"] != setup["model_manifest_sha256"]):
        raise ValueError("Checkpoint differs from recorded weights")
    _, (context, seed) = historical_records(read_json(CONFIG), args.assets, setup["model"],
                                             setup["model_manifest_sha256"])
    if (context, seed) != (setup["context"], setup["seed"]):
        raise ValueError("Archived context or position-bank seed differs")
    backend = (args.huginn_backend_root or args.assets / "local/huginn_backends/loopspec").resolve()
    if verify_huginn_backend(backend, loopspec_commit=upstream["loopspec"],
                             copyloop_commit=upstream["copyloop"]) != setup["backend_manifest_sha256"]:
        raise ValueError("Shared model backend differs from the recorded backend")
    return path, backend, context, seed


def load_replay_executor(args, setup):
    import torch

    from bench.recurrent.sglang_huginn import load_sglang_huginn

    path, backend, context, seed = validate_replay_inputs(args, setup)
    if torch.cuda.device_count() != 1:
        raise ValueError("Pin the original single A800")
    device = torch.cuda.get_device_properties(0)
    replay_uuid = gpu_uuid(device.uuid)
    if (replay_uuid, device.name) != (gpu_uuid(args.replay_gpu_uuid or setup["gpu_uuid"]), setup["gpu"]):
        raise ValueError("Pin the original A800 or the explicitly selected equivalent A800")
    arena = setup["arena"]
    sys.path.insert(0, str(backend))
    try:
        executor = load_sglang_huginn(
            path, setup["target_depth"], arena["logical_kv_slots"], arena["mapping_rows"],
            context=context, seed=seed, coda_depths=tuple(setup["coda_depths"]), deterministic=setup["deterministic"],
            mem_fraction_static=arena["sglang_memory_fraction"], compact_kv=arena["layout"] == "huginn_role_compact",
            share_prompt_kv=arena["shared_prompt_kv"], unified_decode=setup.get("unified_decode_attention", False),
            native_packloop=setup.get("native_packloop_attention", False),
        )
    finally:
        sys.path.pop(0)
    return executor, replay_uuid


def verify_empty_lease(executor, free_order):
    if (executor.sequences or executor.request_coda_groups or executor._prompt_leases
            or getattr(executor, "_partial_prefills", None)
            or len(executor.free) != len(free_order) or set(executor.free) != set(free_order)):
        raise ValueError("Replay did not return the complete KV lease")


def run_replay(args, setup, plan, records, executor, replay_uuid):
    arena = setup["arena"]
    requests = [Request(f"{sample}/{i}", records[sample][0], setup["tokens"])
                for i, sample in enumerate(plan["samples"])]
    row = plan["request_row"]
    request, difference = requests[row], plan["difference"]
    free_order = list(executor.free)
    runtime_options = (executor, setup["batch"], arena["mapping_rows"])

    def replay(*, norm=None, head=None, cutoff=False):
        runtime = WitnessPrefixRuntime(*runtime_options, difference["index"]) if cutoff else Runtime(*runtime_options)
        output_tokens = runtime.output_tokens if cutoff else setup["tokens"]
        capture = WitnessReadout(executor, request, difference, share_prompt_kv=arena["shared_prompt_kv"],
                                 verify_token=not cutoff)
        with ExitStack() as hooks:
            hooks.enter_context(capture.install())
            if norm is not None:
                hooks.enter_context(norm.install())
            if head is not None:
                hooks.enter_context(head.install())
            generated, diagnostic = run_arm(runtime, requests, "ar", setup["draft"], target_depth=setup["target_depth"])
        outputs = [generated.requests[r.request_id].tokens for r in requests]
        if (generated.max_forward_requests != setup["batch"]
                or (setup["batch"] > 1 and generated.mixed_forwards < 1)
                or any(len(tokens) != output_tokens for tokens in outputs) or capture.result is None
                or outputs[row][difference["index"]] != capture.result["actual"]):
            raise ValueError("Replay did not reproduce the full batch and witnessed readout")
        verify_empty_lease(executor, free_order)
        return capture, diagnostic, outputs

    baseline_norm = None
    norm_site = dict(recurrent_loop=args.norm_loop, recurrent_block=args.norm_block)
    if args.norm_counterfactual is not None:
        from scripts.huginn_norm_counterfactual import NormCounterfactual, compare_norms

        baseline_norm = NormCounterfactual(executor, request, difference, args.norm_counterfactual,
                                           replace=False, **norm_site)
    head = None
    if args.prefill_head_counterfactual:
        from scripts.huginn_prefill_head_counterfactual import PrefillHeadCounterfactual

        head = PrefillHeadCounterfactual(executor, requests, row, difference,
                                         share_prompt_kv=arena["shared_prompt_kv"])
    capture, diagnostic, outputs = replay(norm=baseline_norm, head=head)
    if [digest(tokens) for tokens in outputs] != plan["ar_output_sha256"]:
        raise ValueError("Native replay did not reproduce the full archived batch and outputs")
    expected = records[plan["samples"][row]][1]
    if token_difference(outputs[row], expected) != {k: difference[k] for k in ("index", "actual", "expected")}:
        raise ValueError("Archived first difference changed during replay")
    tensors = {"logits": capture.logits}
    report = dict(replay_gpu_uuid=replay_uuid, original_gpu=replay_uuid == setup["gpu_uuid"],
                  readout=capture.result, runtime_diagnostics=diagnostic)
    if head is not None:
        report["prefill_head_counterfactual"] = dict(head.report(capture.logits), observed_native_tokens=outputs)
        tensors.update(head.tensors)
    if baseline_norm is not None:
        executor.free[:] = free_order
        changed_norm = NormCounterfactual(executor, request, difference, args.norm_counterfactual,
                                          replace=True, **norm_site)
        alternate, _, changed = replay(norm=changed_norm, cutoff=True)
        i = difference["index"]
        if any(a[:i] != b[:i] for a, b in zip(outputs, changed, strict=True)):
            raise ValueError("Counterfactual changed an output before the intervened batch step")
        outcome = compare_norms(baseline_norm, changed_norm, capture, alternate, difference["expected"])
        report["norm_counterfactual"] = dict(**outcome, readout=alternate.result,
                                              counterfactual_scope="through_witness",
                                              output_sha256=[digest(tokens) for tokens in changed],
                                              observed_tokens=dict(native=outputs, counterfactual=changed))
        tensors.update(changed_norm.tensors, counterfactual_logits=alternate.logits)
    return report, tensors


def run_prepared_replays(args, setup, plans, records):
    """Reuse weights only; each witness starts with the original empty arena."""
    executor, replay_uuid = load_replay_executor(args, setup)
    free_order = list(executor.free)
    for plan in plans:
        verify_empty_lease(executor, free_order)
        executor.free[:] = free_order
        yield plan, *run_replay(args, setup, plan, records, executor, replay_uuid)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--timing", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--huginn-backend-root", type=Path)
    cli.add_argument("--replay-gpu-uuid", help="Explicit same-SKU alternate A800 for untimed diagnostics only")
    operator = cli.add_mutually_exclusive_group()
    operator.add_argument("--norm-counterfactual", choices=("prelude", "coda", "recurrent"),
                          help="Replace one decode RMSNorm in a second untimed execution")
    operator.add_argument("--prefill-head-counterfactual", action="store_true",
                          help="Shadow the first-output vocabulary projection on all rows of the same prompt")
    cli.add_argument("--norm-loop", type=int, help="Zero-based recurrent loop for the recurrent RMSNorm probe")
    cli.add_argument("--norm-block", type=int, help="Zero-based block whose output RMSNorm is replaced")
    selection = cli.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case-index", type=int, help="Zero-based frozen case index")
    selection.add_argument("--witness-id", action="append",
                           help="Shared-AR witness ID; repeat with --plan-dir or --output-dir")
    cli.add_argument("--request-row", type=int, help="Zero-based request row (defaults to 0 with --case-index)")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", type=project_path, metavar="OUTPUT", help="Write validated inputs without CUDA")
    mode.add_argument("--plan-dir", type=project_path, help="Write per-witness plans after a single CPU audit")
    mode.add_argument("--output", type=project_path, help="Run untimed native AR and save the witnessed target logits")
    mode.add_argument("--output-dir", type=project_path, help="Write one replay and tensor file per witness")
    cli.add_argument("--verify-runtime", action="store_true",
                     help="Also verify the archived execution snapshot when writing CPU plans")
    args = cli.parse_args()
    planning = args.plan_only is not None or args.plan_dir is not None
    per_witness = args.plan_dir is not None or args.output_dir is not None
    if args.norm_counterfactual == "recurrent":
        if args.norm_loop is None or args.norm_block is None or min(args.norm_loop, args.norm_block) < 0:
            cli.error("Recurrent RMSNorm requires --norm-loop and --norm-block")
    elif args.norm_loop is not None or args.norm_block is not None:
        cli.error("--norm-loop and --norm-block require --norm-counterfactual recurrent")
    if args.witness_id is not None and args.request_row is not None:
        cli.error("--request-row requires --case-index")
    if planning and (args.replay_gpu_uuid or args.norm_counterfactual
                                       or args.prefill_head_counterfactual):
        cli.error("Counterfactual and alternate GPU options require --output or --output-dir")
    if args.verify_runtime and not planning:
        cli.error("--verify-runtime requires a CPU plan mode; CUDA runs always verify the runtime")
    witness_ids = args.witness_id or [None]
    if (len(witness_ids) != len(set(witness_ids))
            or (len(witness_ids) > 1 and not per_witness)
            or (per_witness and args.witness_id is None)):
        cli.error("Use distinct --witness-id arguments with --plan-dir or --output-dir")
    output = args.plan_only or args.plan_dir or args.output or args.output_dir
    if output.exists() or (args.output and output.with_suffix(".logits.safetensors").exists()):
        cli.error("Choose a new replay output path")
    payload = args.timing.read_bytes()
    timing = decode_json_bytes(args.timing, payload)
    setup, config = timing["setup"], read_json(CONFIG)
    cases, records = load_cell(config, setup, args.assets, args.reference)
    timing_sha = sha256(payload).hexdigest()
    plan = witness_planner(timing, timing_sha, cases, records, config)
    plans = [plan(args.case_index, args.request_row, witness_id=witness_id) for witness_id in witness_ids]
    if planning:
        if args.verify_runtime:
            validate_replay_inputs(args, setup)
        if args.plan_dir is None:
            write_json(output, plans[0])
        else:
            output.mkdir(parents=True)
            for witness in plans:
                write_json(output / f"{witness['witness_id']}.json", witness)
        return

    from safetensors.torch import save

    for plan in plans:
        if args.norm_counterfactual is not None and plan["difference"]["index"] == 0:
            cli.error("The single-operator counterfactual is decode-only")
        if args.prefill_head_counterfactual and plan["difference"]["index"] != 0:
            cli.error("The head counterfactual is prefill-only")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True)
    for plan, replay_report, tensors in run_prepared_replays(args, setup, plans, records):
        dest = output if args.output_dir is None else args.output_dir / f"{plan['witness_id']}.json"
        sidecar = dest.with_suffix(".logits.safetensors")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with sidecar.open("xb") as handle:
            handle.write(save(tensors))
        write_json(dest, dict(kind="huginn_native_ar_drift_replay", diagnostic_only=True, schema_version=1, plan=plan,
                              logits_sha256=sha256_file(sidecar), **replay_report))


if __name__ == "__main__":
    main()
