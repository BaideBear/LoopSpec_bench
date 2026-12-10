"""Recover Ouro first-difference logits without changing the archived AR batch."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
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
from bench.recurrent.matrix import CONFIG, OURO_DEPTH, sha256_file
from bench.recurrent.runtime import Request, Runtime
from scripts.audit_shared_a800 import _execution_source, _profile
from scripts.compare_a800_independent_ar import check
from scripts.huginn_norm_counterfactual import fingerprint
from scripts.run_shared_a800_cell import verify_preflight_upstream, verify_upstream


def require_native_ouro(setup):
    arena = setup["arena"]
    if (not setup["model"].startswith("ouro-") or setup["target_depth"] != OURO_DEPTH
            or _profile(setup) != "native-packloop" or setup["deterministic"] is not True
            or setup.get("audit_target_logits") is not False or arena["layout"] != "rectangular"
            or arena["shared_prompt_kv"] is not False
            or any(name in setup for name in ("prefill_chunk_tokens", "sampling", "ouro_checkpoint_rmsnorm_sha256"))):
        raise ValueError("Expected a native deterministic Ouro AR mismatch")


def replay_plan(kind, source_sha256, setup, groups):
    if not groups:
        raise ValueError("No verified first mismatch in the selected case")
    return dict(kind=kind, schema_version=1, diagnostic_only=True, source_sha256=source_sha256,
                execution_source_sha256=_execution_source(setup), host=setup["host"], gpu_uuid=setup["gpu_uuid"],
                git_commit=setup["git_commit"], model=setup["model"], batch=setup["batch"], groups=groups)


def plan_groups(report, records, source_sha256, *, case_index=None):
    """Keep all peers of each divergent request, even when they match HF."""
    setup = report["setup"]
    require_native_ouro(setup)
    if report["status"] != "mismatch":
        raise ValueError("Expected a failed AR-only preflight")
    groups = []
    for index, group in enumerate(report["cases"]):
        if case_index is not None and index != case_index:
            continue
        samples = group["samples"]
        rows = group["arms"]["ar"]["requests"]
        witnesses = []
        for row_index, (sample, row) in enumerate(zip(samples, rows, strict=True)):
            diff = row["first_hf_ar_difference"]
            if diff is not None:
                prompt, target = records[sample]
                prefix = (*prompt, *target[:diff["index"]])
                witnesses.append(dict(request_row=row_index, request_id=row["request_id"], **diff,
                                      prefix_sha256=digest(prefix), prefix_tokens=len(prefix)))
        if witnesses:
            groups.append(dict(case_index=index, samples=samples, witnesses=witnesses,
                               ar_output_sha256=[row["output_sha256"] for row in rows]))
    return replay_plan("ouro_native_ar_preflight_replay_plan", source_sha256, setup, groups)


def plan_drift_groups(timing, source_sha256, cases, records, config, *, case_index=None):
    """Replay the common AR arm from sealed pairs, never a speculative witness."""
    from scripts.audit_a800_drift_collection import audit

    setup = timing["setup"]
    require_native_ouro(setup)
    checked = audit(timing, cases, records, config["speculative_methods"], config["datasets"])
    work = checked["attribution_worklist"]
    groups, excluded = {}, []
    ambiguous = {item["case_index"] for item in work["multiple_ar_outcomes"]}
    for witness in work["pending"]:
        ix, row = witness["case_index"], witness["request_row"]
        if case_index is not None and ix != case_index:
            continue
        if witness["comparison"] != "shared_ar_vs_hf":
            excluded.append(witness["witness_id"])
            continue
        if ix in ambiguous:
            raise ValueError(f"Case {ix} has multiple shared AR trajectories")
        group = groups.setdefault(ix, dict(case_index=ix, samples=witness["samples"],
                                          ar_output_sha256=witness["ar_output_sha256"], witnesses=[]))
        group["witnesses"].append(dict(request_row=row, request_id=f"{group['samples'][row]}/{row}",
                                       witness_id=witness["witness_id"], **witness["difference"]))
    plan = replay_plan("ouro_native_ar_drift_replay_plan", source_sha256, setup, list(groups.values()))
    return dict(plan, settings_sha256=work["settings_sha256"], method_witnesses_not_replayed=excluded)


class LogitWitnesses:
    """Observe only the selected native target readouts and their logical KV routes."""

    def __init__(self, executor, group, counterfactual=None):
        self.executor = executor
        self.counterfactual = counterfactual
        self.expected = {(w["request_id"], w["prefix_tokens"]): w for w in group["witnesses"]}
        self.case_index = group["case_index"]
        self.tokens = {}
        self.observed = {}
        self.logits = {}

    def observe(self, rid, path, logits, row):
        key = rid, len(path)
        if key not in self.expected:
            return
        witness = self.expected[key]
        name = f"case{self.case_index}_row{witness['request_row']}"
        if (name in self.observed or len(set(path)) != len(path) or logits.ndim != 1
                or not 0 <= min(witness["actual"], witness["expected"])
                or max(witness["actual"], witness["expected"]) >= len(logits)
                or not bool(logits.isfinite().all())):
            raise ValueError("Ambiguous or invalid Ouro readout")
        prefix = tuple(self.tokens[slot] for slot in path)
        actual, expected = witness["actual"], witness["expected"]
        if digest(prefix) != witness["prefix_sha256"] or int(logits.argmax()) != actual:
            raise ValueError("Native Ouro readout lost the archived prefix or token")
        self.logits[name] = logits.detach().cpu().contiguous()
        self.observed[name] = dict(**witness, logical_slots_sha256=digest(path), logits_dtype=str(logits.dtype),
                                   native_minus_hf_logit=float(logits[actual].float() - logits[expected].float()))
        if self.counterfactual is not None:
            scores, evidence = self.counterfactual.witness(witness["index"], row, logits, actual, expected)
            self.logits[f"{name}_counterfactual"] = scores
            self.observed[name]["logical_slots"] = list(path)
            self.observed[name]["counterfactual"] = evidence

    @contextmanager
    def install(self):
        ex = self.executor
        prompt_writes, decode_writes = ex._audit_prompt_writes, ex._audit_decode_writes
        prefill, readout = ex._prefill_selected, ex._readout_selected

        def write_prompt(prompts, prefixes):
            for prompt, prefix in zip(prompts, prefixes, strict=True):
                self.tokens.update(zip(prefix, prompt, strict=True))
            return prompt_writes(prompts, prefixes)

        def write_decode(lanes, states):
            self.tokens.update((state.slot, lane.token) for lane, state in zip(lanes, states, strict=True))
            return decode_writes(lanes, states)

        def observe_prefill(logits, batch, indices):
            for index in indices:
                rid = batch[index].request.request_id
                self.observe(rid, ex.sequences[rid].prefix, logits[index], index)
            return prefill(logits, batch, indices)

        def observe_decode(logits, lanes, routes, indices):
            for row, (lane, index) in enumerate(zip(lanes, indices, strict=True)):
                if lane.readout == "target":
                    history, suffix = routes[index]
                    self.observe(lane.key[0], (*history, *suffix), logits[row], row)
            return readout(logits, lanes, routes, indices)

        with ExitStack() as hooks:
            for name, callback in (("_audit_prompt_writes", write_prompt), ("_audit_decode_writes", write_decode),
                                   ("_prefill_selected", observe_prefill), ("_readout_selected", observe_decode)):
                hooks.enter_context(patch.object(ex, name, callback))
            yield


class LastStepNorm:
    """Branch an attention-free readout after the same final core invocation."""

    def __init__(self, executor, group):
        self.executor = executor
        self.steps = {row["index"] for row in group["witnesses"]}
        self.step = self.calls = 0
        self.operands = self.alternative = None
        self.tensors = {}

    @contextmanager
    def install(self):
        import torch

        ex = self.executor
        post, norm = ex.model.post_executor, ex.model.recurrent_executor.step_norm
        if (ex.model.attention_layers["post"] or post.blocks or post.final_norm is not None
                or norm.cast_x_before_out_mul is not False or norm.weight.dtype != torch.float16):
            raise ValueError("Expected the original Ouro final-step norm and a projection-only readout")
        readout = ex.bridge.readout

        def capture(module, args, output):
            if self.step not in self.steps:
                return
            self.calls += 1
            self.operands = args, output

        def compare(state, batch):
            native = readout(state, batch)
            self.alternative = None
            if self.step in self.steps:
                if self.calls != ex.depth or self.operands is None:
                    raise ValueError("Expected the final norm of every recurrent pass before readout")
                (x,), normalized = self.operands
                if (x.dtype != torch.float16 or x.shape != normalized.shape
                        or norm.weight.shape != x.shape[-1:] or not torch.equal(normalized, state.hidden)):
                    raise ValueError("Native readout does not consume the captured final-step norm")
                operands = dict(input=x, weight=norm.weight, native=normalized)
                inputs = {name: fingerprint(value) for name, value in operands.items()}
                with patch.object(norm, "cast_x_before_out_mul", True):
                    alternate = norm.forward(x)
                if (alternate.shape, alternate.dtype, alternate.stride()) != (
                        normalized.shape, normalized.dtype, normalized.stride()):
                    raise ValueError("Counterfactual RMSNorm changed the readout tensor geometry")
                native_before = native.clone()
                changed = readout(replace(state, hidden=alternate), batch)
                if (not torch.equal(native, native_before) or native.shape != changed.shape or native.dtype != changed.dtype):
                    raise ValueError("Counterfactual readout altered the native arm")
                if inputs != {name: fingerprint(value) for name, value in operands.items()}:
                    raise ValueError("Counterfactual altered the captured native operands")
                delta = int((normalized != alternate).count_nonzero())
                if not delta and not torch.equal(native, changed):
                    raise ValueError("Head logits changed on identical norm outputs")
                operands["replacement"] = alternate
                self.tensors.update({f"step{self.step}_{name}": value.detach().cpu().contiguous()
                                     for name, value in operands.items()})
                self.alternative = self.step, changed, delta, inputs
            self.operands = None
            self.calls = 0
            self.step += 1
            return native

        hook = norm.register_forward_hook(capture)
        try:
            with patch.object(ex.bridge, "readout", compare):
                yield
        finally:
            hook.remove()

    def witness(self, step, row, native, actual, expected):
        if self.alternative is None or self.alternative[0] != step:
            raise ValueError("Counterfactual did not reach the same readout as the archived witness")
        _, logits, norm_delta, inputs = self.alternative
        values = logits[row].detach().cpu().contiguous()
        if not bool(values.isfinite().all()):
            raise ValueError("Nonfinite counterfactual logits")
        token = int(values.argmax())
        return values, dict(operator="final_step_rmsnorm_cast_before_multiply", token=token,
                            norm_inputs=inputs,
                            restored_hf_token=token == expected, changed_token=token != actual,
                            changed_norm_elements_in_batch=norm_delta,
                            changed_logit_elements=int((native.detach().cpu() != values).count_nonzero()),
                            native_minus_hf_logit=float(values[actual].float() - values[expected].float()))


def replay_groups(executor, setup, plan, records, *, last_step_norm=False):
    arena = setup["arena"]
    runtime = Runtime(executor, setup["batch"], arena["mapping_rows"])
    free = list(executor.free)
    outputs, all_logits = [], {}
    for group in plan["groups"]:
        requests = [Request(f"{sample}/{i}", records[sample][0], setup["tokens"])
                    for i, sample in enumerate(group["samples"])]
        probe = LastStepNorm(executor, group) if last_step_norm else None
        capture = LogitWitnesses(executor, group, probe)
        with capture.install(), (probe.install() if probe else nullcontext()):
            result, _ = run_arm(runtime, requests, "ar", setup["draft"], target_depth=setup["target_depth"])
        generated = [result.requests[r.request_id].tokens for r in requests]
        if (result.max_forward_requests != setup["batch"] or (setup["batch"] > 1 and not result.mixed_forwards)
                or [digest(seq) for seq in generated] != group["ar_output_sha256"]
                or len(capture.observed) != len(group["witnesses"])):
            raise ValueError(f"Did not reproduce the archived full AR group {group['case_index']}")
        for witness in group["witnesses"]:
            row = witness["request_row"]
            expected = records[group["samples"][row]][1]
            if token_difference(generated[row], expected) != {k: witness[k] for k in ("index", "actual", "expected")}:
                raise ValueError("First difference changed during replay")
        outputs.append(dict(case_index=group["case_index"], readouts=capture.observed))
        all_logits.update(capture.logits)
        if probe is not None:
            outputs[-1]["native_tokens"] = generated
            all_logits.update({f"case{group['case_index']}_{name}": tensor for name, tensor in probe.tensors.items()})
        if executor.sequences or len(executor.free) != len(free) or set(executor.free) != set(free):
            raise ValueError("Replay did not return the complete KV lease")
    return outputs, all_logits


def verify_archived_runner(assets, setup, *, check_cuda):
    import torch

    source = {p.name: sha256_file(p) for p in (ROOT / "bench/recurrent").glob("*.py")}
    if (source != setup["code_sha256"] or git_revision(ROOT) != setup["git_commit"]
            or socket.gethostname() != setup["host"]
            or {pkg: version(pkg) for pkg in setup["runtime"]} != setup["runtime"]):
        raise ValueError("Use the exact archived execution snapshot, host and runtime")
    verify_preflight_upstream(setup["git_commit"], verify_upstream(False))
    model = assets / "models" / MODELS[setup["model"]]
    manifest = read_json(model / "benchmark_manifest.json")
    if manifest["weights_verified"] is not True or manifest["manifest_sha256"] != setup["model_manifest_sha256"]:
        raise ValueError("Checkpoint differs from recorded weights")
    if not check_cuda:
        return model, None
    if torch.cuda.device_count() != 1:
        raise ValueError("Pin the original single A800")
    card = torch.cuda.get_device_properties(0)
    identity = dict(host=socket.gethostname(), gpu_uuid=str(UUID(str(card.uuid).removeprefix("GPU-"))),
                    gpu=card.name)
    if any(setup[key] != value for key, value in identity.items()):
        raise ValueError("Pin the original single A800")
    return model, identity


def load_archived_runner(assets, setup):
    from bench.recurrent.sglang_ouro import load_sglang_ouro

    model, identity = verify_archived_runner(assets, setup, check_cuda=True)
    arena = setup["arena"]
    # The archived Ouro benchmark uses the loader's runner defaults; its
    # recorded seed/context are benchmark settings, not loader arguments.
    executor = load_sglang_ouro(model, setup["target_depth"], arena["logical_kv_slots"], arena["mapping_rows"],
                               deterministic=True, mem_fraction_static=arena["sglang_memory_fraction"],
                               native_packloop=True)
    return executor, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--preflight", type=Path)
    source.add_argument("--timing", type=Path, help="Use a sealed numerical-drift collection")
    parser.add_argument("--case-index", type=int)
    parser.add_argument("--verify-runtime", action="store_true", help="Check the pinned archive without initializing CUDA")
    parser.add_argument("--last-step-norm", action="store_true", help="Also branch the final recurrent RMSNorm")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", type=project_path)
    mode.add_argument("--output", type=project_path)
    args = parser.parse_args()
    if args.plan_only is not None and args.last_step_norm:
        parser.error("--last-step-norm requires --output")
    if args.verify_runtime and args.plan_only is None:
        parser.error("--verify-runtime requires --plan-only")
    output = args.plan_only or args.output
    sidecar = output.with_suffix(".logits.safetensors")
    if output.exists() or (args.output and sidecar.exists()):
        parser.error("Choose a new replay output")
    config = read_json(CONFIG)
    path = args.preflight or args.timing
    raw = path.read_bytes()
    report = decode_json_bytes(path, raw)
    setup = report["setup"]
    if args.preflight:
        check(report, config, args.assets, args.reference)
        _, records = load_cell(config, dict(setup, repeats=config["repeats"]), args.assets, args.reference,
                               ar_preflight=True)
        plan = plan_groups(report, records, sha256(raw).hexdigest(), case_index=args.case_index)
    else:
        cases, records = load_cell(config, setup, args.assets, args.reference)
        plan = plan_drift_groups(report, sha256(raw).hexdigest(), cases, records, config, case_index=args.case_index)
    if args.plan_only is not None:
        if args.verify_runtime:
            verify_archived_runner(args.assets, setup, check_cuda=False)
        write_json(output, plan)
        print(f"{sum(len(g['witnesses']) for g in plan['groups'])} witnesses in {len(plan['groups'])} native groups")
        return

    from safetensors.torch import save

    executor, identity = load_archived_runner(args.assets, setup)
    groups, tensors = replay_groups(executor, setup, plan, records, last_step_norm=args.last_step_norm)
    output.parent.mkdir(parents=True, exist_ok=True)
    with sidecar.open("xb") as stream:
        stream.write(save(tensors))
    kind = "ouro_native_ar_preflight_replay" if args.preflight else "ouro_native_ar_drift_replay"
    write_json(output, dict(kind=kind, schema_version=2, diagnostic_only=True,
                            plan=plan, groups=groups, runtime_identity=identity,
                            logits_sha256=sha256_file(sidecar)))


if __name__ == "__main__":
    main()
