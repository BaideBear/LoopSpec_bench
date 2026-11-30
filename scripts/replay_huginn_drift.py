"""Reproduce an archived Huginn shared-AR witness with the original native runner."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import socket
import sys
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, ROOT, UPSTREAM, decode_json_bytes, digest, git_revision, project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.benchmark import run_arm, token_difference
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE, historical_records, sha256_file
from bench.recurrent.runtime import Request, Runtime
from scripts.audit_a800_drift_collection import audit
from scripts.run_shared_a800_cell import verify_preflight_upstream, verify_upstream


def plan_witness(timing, timing_sha, cases, records, config, case_index=None, row=None, *, witness_id=None):
    setup = timing["setup"]
    if (setup["model"], setup["target_depth"], setup["initial_state"]) != (
        "huginn-3.5b", HUGINN_DEPTH, HUGINN_INITIAL_STATE,
    ) or setup.get("audit_target_logits") or setup.get("prefill_chunk_tokens") is not None:
        raise ValueError("Expected a fixed-batch native Huginn timing artifact")
    report = audit(timing, cases, records, config["speculative_methods"], config["datasets"])
    work = report["attribution_worklist"]
    if witness_id is not None:
        if case_index is not None or row is not None:
            raise ValueError("Select a witness ID or case and row, not both")
        witness = next((w for w in work["pending"] if w["witness_id"] == witness_id), None)
        if witness is None or witness["comparison"] != "shared_ar_vs_hf":
            raise ValueError("Choose a shared-AR versus HF witness from this timing artifact")
        case_index, row = witness["case_index"], witness["request_row"]
    else:
        row = 0 if row is None else row
    if (type(case_index) is not int or type(row) is not int
            or not 0 <= case_index < report["completed_cases"] or not 0 <= row < setup["batch"]):
        raise ValueError("Choose a request row from an already sealed case")
    samples = cases[case_index]
    offset = case_index * setup["repeats"] * len(setup["methods"])
    pairs = timing["pairs"][offset:offset + setup["repeats"] * len(setup["methods"])]
    if witness_id is None:
        if any(w["case_index"] == case_index for w in work["multiple_ar_outcomes"]):
            raise ValueError("Shared AR has multiple outcomes in this case; select an explicit witness ID")
        witness = next((w for w in work["pending"] if w["comparison"] == "shared_ar_vs_hf"
                        and (w["case_index"], w["request_row"]) == (case_index, row)), None)
        if witness is None:
            raise ValueError("The selected shared AR request has no first HF difference")
    pair_keys = {(p["method"], p["repeat"]) for p in witness["pairs"]}
    pairs = [p for p in pairs if (p["method"], p["repeat"]) in pair_keys]
    return dict(
        schema_version=1, kind="huginn_shared_ar_witness_plan", diagnostic_only=True,
        timing_sha256=timing_sha, settings_sha256=work["settings_sha256"], witness_id=witness["witness_id"],
        execution_source_sha256=report["execution_source_sha256"], gpu_uuid=setup["gpu_uuid"],
        case_index=case_index, samples=list(samples), request_row=row, difference=witness["difference"],
        ar_output_sha256=witness["ar_output_sha256"], archived_pairs=len(pairs),
        shared_ar_matching_pairs=sum(p["shared_ar_match"] for p in pairs),
    )


class WitnessReadout:
    """Observe the existing KV write and coda route without setting executor.audit."""

    def __init__(self, executor, request, difference, *, share_prompt_kv):
        self.executor, self.request, self.witness = executor, request, difference
        self.share_prompt_kv = share_prompt_kv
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
        if (digest(prefix), token) != (self.witness["prefix_sha256"], self.witness["actual"]):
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


def run_replay(args, setup, plan, records):
    import torch

    from bench.recurrent.sglang_huginn import load_sglang_huginn, verify_huginn_backend

    source = {p.name: sha256_file(p) for p in (ROOT / "bench/recurrent").glob("*.py")}
    if (source != setup["code_sha256"] or git_revision(ROOT) != setup["git_commit"]
            or socket.gethostname() != setup["host"]
            or {pkg: version(pkg) for pkg in setup["runtime"]} != setup["runtime"]):
        raise ValueError("Use the exact archived execution snapshot, host and runtime")
    verify_preflight_upstream(setup["git_commit"], verify_upstream(True))
    if torch.cuda.device_count() != 1:
        raise ValueError("Pin the original single A800")
    device = torch.cuda.get_device_properties(0)
    if (str(device.uuid), device.name) != (setup["gpu_uuid"], setup["gpu"]):
        raise ValueError("Pin the original single A800")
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
    if verify_huginn_backend(backend, loopspec_commit=git_revision(UPSTREAM["loopspec"]),
                             copyloop_commit=git_revision(UPSTREAM["copyloop"])) != setup["backend_manifest_sha256"]:
        raise ValueError("Shared model backend differs from the recorded backend")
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
    requests = [Request(f"{sample}/{i}", records[sample][0], setup["tokens"])
                for i, sample in enumerate(plan["samples"])]
    row = plan["request_row"]
    capture = WitnessReadout(executor, requests[row], plan["difference"], share_prompt_kv=arena["shared_prompt_kv"])
    runtime = Runtime(executor, setup["batch"], arena["mapping_rows"])
    with capture.install():
        generated, diagnostic = run_arm(runtime, requests, "ar", setup["draft"], target_depth=setup["target_depth"])
    outputs = [generated.requests[r.request_id].tokens for r in requests]
    if (generated.max_forward_requests != setup["batch"]
            or (setup["batch"] > 1 and generated.mixed_forwards < 1)
            or [digest(tokens) for tokens in outputs] != plan["ar_output_sha256"]
            or capture.result is None):
        raise ValueError("Native replay did not reproduce the full archived batch and outputs")
    expected = records[plan["samples"][row]][1]
    if token_difference(outputs[row], expected) != {k: plan["difference"][k] for k in ("index", "actual", "expected")}:
        raise ValueError("Archived first difference changed during replay")
    return capture, diagnostic


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--timing", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--huginn-backend-root", type=Path)
    selection = cli.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case-index", type=int, help="Zero-based frozen case index")
    selection.add_argument("--witness-id", help="Shared-AR witness ID from the attribution worklist")
    cli.add_argument("--request-row", type=int, help="Zero-based request row (defaults to 0 with --case-index)")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", type=project_path, metavar="OUTPUT", help="Write validated inputs without CUDA")
    mode.add_argument("--output", type=project_path, help="Run untimed native AR and save the witnessed target logits")
    args = cli.parse_args()
    if args.witness_id is not None and args.request_row is not None:
        cli.error("--request-row requires --case-index")
    output = args.plan_only or args.output
    sidecar = output.with_suffix(".logits.safetensors")
    if output.exists() or (args.output and sidecar.exists()):
        cli.error("Choose a new replay output path")
    payload = args.timing.read_bytes()
    timing = decode_json_bytes(args.timing, payload)
    setup, config = timing["setup"], read_json(CONFIG)
    cases, records = load_cell(config, setup, args.assets, args.reference)
    plan = plan_witness(timing, sha256(payload).hexdigest(), cases, records, config, args.case_index, args.request_row,
                        witness_id=args.witness_id)
    if args.plan_only is not None:
        write_json(output, plan)
        return

    from safetensors.torch import save

    capture, diagnostic = run_replay(args, setup, plan, records)
    output.parent.mkdir(parents=True, exist_ok=True)
    with sidecar.open("xb") as handle:
        handle.write(save({"logits": capture.logits}))
    write_json(output, dict(kind="huginn_native_ar_drift_replay", diagnostic_only=True, schema_version=1, plan=plan,
                            readout=capture.result, logits_sha256=sha256_file(sidecar), runtime_diagnostics=diagnostic))


if __name__ == "__main__":
    main()
