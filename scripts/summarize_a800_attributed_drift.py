"""Release paired A800 speedups separately when every drift witness is accounted for."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import decode_json_bytes, digest, project_path, read_json, write_json
from bench.recurrent.a800_summary import _group, _performance, load_cell
from bench.recurrent.benchmark import token_difference
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH
from scripts.audit_a800_drift_collection import _sha, audit
from scripts.huginn_norm_counterfactual import fingerprint
from scripts.huginn_prefill_head_counterfactual import HEAD_OPERATOR, HEAD_PROOF_SCHEMA
from scripts.replay_huginn_drift import witness_planner


# Layer counts for the frozen Huginn-3.5B checkpoint, not the draft model.
HUGINN_LAYERS = {"pre": 2, "recurrent": 4, "post": 2}


def verify_norm_replacement(x, weight, replacement, eps):
    """Check the checkpoint-style RMSNorm without requiring an identical CUDA reduction."""
    import torch

    width = x.shape[-1]
    if x.dtype != torch.bfloat16 or not 0 < width <= 65536:
        raise ValueError("Expected Huginn BF16 RMSNorm operands")
    values = x.double()
    squared = values.square()
    base = squared.mean(-1, keepdim=True) + eps
    fp32 = torch.finfo(torch.float32)
    if not bool((squared.sum(-1) <= fp32.max).all() and ((base >= fp32.tiny) & (base <= fp32.max)).all()):
        raise ValueError("Unsupported RMSNorm float32 accumulation range")

    # Positive FP32 squares are reduced before rsqrt. Bound the reduction
    # error independent of summation order, with room for the scalar ops.
    normalized = values * base.rsqrt()
    slack = normalized.abs() * ((width + 16) * (fp32.eps / 2))
    lower = (normalized - slack).to(x.dtype) * weight
    upper = (normalized + slack).to(x.dtype) * weight
    if not bool(((replacement >= torch.minimum(lower, upper)) &
                 (replacement <= torch.maximum(lower, upper))).all()):
        raise ValueError("Replacement is not the checkpoint RMSNorm of the captured input")


def inspect_norm_report(report, sidecar, plan, records):
    """Recompute both positive and negative original-card RMSNorm replay outcomes."""
    from safetensors.torch import load

    if (report["kind"], report["schema_version"], report["diagnostic_only"]) != (
            "huginn_native_ar_drift_replay", 1, True):
        raise ValueError("Expected an untimed Huginn replay")
    if (report["plan"] != plan or report["original_gpu"] is not True
            or report["replay_gpu_uuid"] != plan["gpu_uuid"]):
        raise ValueError("Replay is not on the original A800 or does not match the archived witness")
    if sha256(sidecar).hexdigest() != report["logits_sha256"]:
        raise ValueError("RMSNorm replay tensor digest mismatch")
    if {key for key in report if key.endswith(("_counterfactual", "_screen"))} != {"norm_counterfactual"}:
        raise ValueError("Expected exactly one Huginn RMSNorm intervention")
    change = report["norm_counterfactual"]
    difference = plan["difference"]
    i, row = difference["index"], plan["request_row"]
    actual, expected = difference["actual"], difference["expected"]
    prompt, target = records[plan["samples"][row]]
    tokens = change["observed_tokens"]
    n = len(plan["samples"])
    scope = change.get("counterfactual_scope", "full_output")
    expected_lengths = {"native": len(target),
                        "counterfactual": i + 1 if scope == "through_witness" else len(target)}
    if (not 1 <= i < len(target) or scope not in ("full_output", "through_witness")
            or tokens.keys() != expected_lengths.keys()
            or any(len(arm) != n or any(len(out) != expected_lengths[name] or
                                       any(type(t) is not int or t < 0 for t in out) for out in arm)
                   for name, arm in tokens.items())
            or [digest(out) for out in tokens["native"]] != plan["ar_output_sha256"]
            or [digest(out) for out in tokens["counterfactual"]] != change["output_sha256"]
            or any(tuple(a[:i]) != tuple(b[:i]) for a, b in zip(tokens["native"], tokens["counterfactual"], strict=True))
            or token_difference(tokens["native"][row], target) != dict(index=i, actual=actual, expected=expected)
            or digest(tuple(prompt) + tuple(tokens["native"][row][:i])) != difference["prefix_sha256"]):
        raise ValueError("Counterfactual did not preserve the entire batch prefix and archived native divergence")

    native, alternate = report["readout"], change["readout"]
    alternate_token = tokens["counterfactual"][row][i]
    path = native["physical_slots"]
    if (any(native[k] != alternate[k] for k in ("prefix_sha256", "prefix_tokens", "physical_slots", "logits_dtype"))
            or (native["prefix_sha256"], native["prefix_tokens"]) != (
                difference["prefix_sha256"], difference["prefix_tokens"])
            or len(path) != difference["prefix_tokens"] or len(set(path)) != len(path)
            or any(type(slot) is not int or slot < 0 for slot in path)
            or (native["actual"], alternate["actual"]) != (actual, alternate_token)):
        raise ValueError("Replay did not follow the original readout prefix and KV route")
    operator = change["operator"]
    role = operator["role"]
    routes = operator["routes"]
    requests = {f"{sample}/{j}" for j, sample in enumerate(plan["samples"])}
    match = next((entry for entry in routes if entry["request_id"] == f"{plan['samples'][row]}/{row}"), None)
    site_keys = {"loop", "block", "module"}
    site = {}
    if role == "recurrent":
        if (not site_keys <= operator.keys() or operator["module"] != "norm_4"
                or type(operator["loop"]) is not int or not 0 <= operator["loop"] < HUGINN_DEPTH
                or type(operator["block"]) is not int or not 0 <= operator["block"] < HUGINN_LAYERS["recurrent"]):
            raise ValueError("Invalid recurrent RMSNorm site")
        site = {k: operator[k] for k in sorted(site_keys)}
    elif site_keys & operator.keys():
        raise ValueError("Unexpected recurrent RMSNorm site for another role")
    if (role not in ("prelude", "recurrent", "coda")
            or type(operator["calls"]) is not int or operator["calls"] != (2 if role == "coda" else 1)
            or type(operator["eps"]) not in (int, float) or not isfinite(operator["eps"]) or operator["eps"] <= 0
            or len(routes) != n or {entry["request_id"] for entry in routes} != requests
            or any(type(entry["position"]) is not int or entry["position"] < 0
                   or len(entry["kv_path"]) != entry["position"] + 1
                   or len(set(entry["kv_path"])) != len(entry["kv_path"])
                   or any(type(slot) is not int or slot < 0 for slot in entry["kv_path"]) for entry in routes)
            or any((entry["token"], entry["position"]) != (
                       tokens["native"][j][i - 1], len(records[sample][0]) + i - 1)
                   for j, sample in enumerate(plan["samples"])
                   for entry in routes if entry["request_id"] == f"{sample}/{j}")
            or (match["token"], match["position"]) != (tokens["native"][row][i - 1], len(path) - 1)
            or (role == "coda" and match["kv_path"] != path)):
        raise ValueError("Replay does not isolate the intended RMSNorm invocation")
    kv = change.get("historical_kv", {})
    history = kv.get("native")
    expected_timelines = dict(HUGINN_LAYERS, recurrent=HUGINN_DEPTH * HUGINN_LAYERS["recurrent"])
    if (set(kv) != {"native", "counterfactual"} or not isinstance(history, dict)
            or history != kv["counterfactual"]
            or history["sha256_by_role"].keys() != expected_timelines.keys()
            or not all(map(_sha, history["sha256_by_role"].values()))
            or history["layer_timelines"] != expected_timelines
            or any(type(k) is not int for k in history["layer_timelines"].values())
            or history["request_positions_sha256"] != digest([(r["request_id"], r["position"]) for r in routes])):
        raise ValueError("Replay did not preserve actual historical KV in the full batch")

    tensors = load(sidecar)
    inputs = operator["inputs"]
    if set(inputs) != {"norm_input", "norm_weight", "norm_native"} or set(tensors) != {
        *inputs, "norm_replacement", "logits", "counterfactual_logits",
    }:
        raise ValueError("Missing actual RMSNorm and target logit operands")
    for name, info in inputs.items():
        actual_info = fingerprint(tensors[name])
        if any(actual_info[k] != info[k] for k in ("sha256", "shape", "dtype")):
            raise ValueError("RMSNorm sidecar disagrees with captured operands")
    x, w, norm, replacement = (tensors[k] for k in ("norm_input", "norm_weight", "norm_native", "norm_replacement"))
    left, right = (tensors[k] for k in ("logits", "counterfactual_logits"))
    for value in (replacement, left, right):
        fingerprint(value)
    if (x.ndim != 2 or len(x) != n or w.shape != x.shape[-1:] or norm.shape != x.shape
            or replacement.shape != x.shape or any(v.dtype != x.dtype for v in (w, norm, replacement))
            or left.ndim != 1 or left.shape != right.shape or left.dtype != right.dtype
            or str(left.dtype) != native["logits_dtype"] or not 0 <= min(actual, expected, alternate_token)
            or max(actual, expected, alternate_token) >= len(left)):
        raise ValueError("Unexpected RMSNorm or target logit geometry")
    verify_norm_replacement(x, w, replacement, operator["eps"])
    norm_delta, logit_delta = int((norm != replacement).sum()), int((left != right).sum())
    native_margin, counterfactual_margin = (
        float(v[actual].float() - v[expected].float()) for v in (left, right)
    )
    status = ("restored_reference_token" if alternate_token == expected else
              "same_token" if alternate_token == actual else "changed_to_other_token")
    recomputed = dict(status=status, native_argmax=actual, counterfactual_argmax=alternate_token,
                      reference_token=expected, norm_changed_elements=norm_delta, logits_changed_elements=logit_delta,
                      native_margin=native_margin, counterfactual_margin=counterfactual_margin)
    if (not norm_delta and logit_delta or (int(left.argmax()), int(right.argmax())) != (actual, alternate_token)
            or any(change[key] != value for key, value in recomputed.items())):
        raise ValueError("Tensor replay does not demonstrate the recorded token flip or unchanged outcome")
    return dict(witness_id=plan["witness_id"], sidecar_sha256=report["logits_sha256"],
                source_timing_sha256=plan["timing_sha256"], operator=f"{role}_rmsnorm",
                historical_kv_sha256=digest(history), diagnostic_only=True, outcome=recomputed, **site)


def verify_norm_report(report, sidecar, plan, records):
    """Only restored reference tokens are eligible for formal causal attribution."""
    checked = inspect_norm_report(report, sidecar, plan, records)
    if checked.pop("outcome")["status"] != "restored_reference_token":
        raise ValueError("RMSNorm replay did not restore the archived reference token")
    del checked["diagnostic_only"]
    return checked


def verify_prefill_head_report(report, sidecar, plan, setup, records):
    """Verify a shadow projection from the same original prefill, not a second KV execution."""
    import torch
    from safetensors.torch import load

    if (report["kind"], report["schema_version"], report["diagnostic_only"], report["plan"]) != (
            "huginn_native_ar_drift_replay", 1, True, plan):
        raise ValueError("Expected an untimed Huginn replay bound to this sealed timing case")
    if report["original_gpu"] is not True or report["replay_gpu_uuid"] != plan["gpu_uuid"]:
        raise ValueError("Huginn vocabulary head replay is not on the original A800")
    if sha256(sidecar).hexdigest() != report["logits_sha256"]:
        raise ValueError("Vocabulary head replay tensor digest mismatch")

    op = report["prefill_head_counterfactual"]
    if (type(op.get("proof_schema")) is not int
            or (op["proof_schema"], op.get("operator")) != (HEAD_PROOF_SCHEMA, HEAD_OPERATOR)):
        raise ValueError("Expected the same-forward vocabulary head proof schema")
    diff, row = plan["difference"], plan["request_row"]
    actual, expected = diff["actual"], diff["expected"]
    samples, outputs = plan["samples"], op["observed_native_tokens"]
    prompt, target = records[samples[row]]
    if (diff["index"] != 0 or len(outputs) != len(samples)
            or any(len(tokens) != len(records[sample][1]) or any(type(t) is not int or t < 0 for t in tokens)
                   for tokens, sample in zip(outputs, samples, strict=True))
            or [digest(tokens) for tokens in outputs] != plan["ar_output_sha256"]
            or token_difference(outputs[row], target) != dict(index=0, actual=actual, expected=expected)):
        raise ValueError("Vocabulary head replay changed the archived full batch")

    prompts = [tuple(records[sample][0]) for sample in samples]
    shared = setup["arena"]["shared_prompt_kv"]
    owners = list(dict.fromkeys(prompts)) if shared else prompts
    owner = owners.index(tuple(prompt)) if shared else row
    readout = report["readout"]
    path = readout["physical_slots"]
    if (any(type(op[key]) is not int for key in ("native_rows", "native_row", "shadow_rows"))
            or (op["native_rows"], op["native_row"], op["shadow_rows"]) != (len(owners), owner, len(prompt))
            or op["native_rows"] == op["shadow_rows"]
            or len(prompt) != diff["prefix_tokens"]
            or digest(prompt) != diff["prefix_sha256"]
            or (readout["prefix_sha256"], readout["prefix_tokens"], readout["actual"]) != (
                diff["prefix_sha256"], len(prompt), actual)
            or (op["projected_prompt_sha256"], op["coda_physical_slots"]) != (diff["prefix_sha256"], path)
            or len(path) != len(prompt) or len(set(path)) != len(path)
            or any(type(slot) is not int or slot < 0 for slot in path)):
        raise ValueError("Vocabulary head replay changed the archived prompt or coda path")

    tensors = load(sidecar)
    names = {"prefill_head_input", "prefill_head_shadow_input", "prefill_head_weight_rows", "prefill_head_logits"}
    if set(tensors) != names | {"logits"} or set(op["tensors"]) != names:
        raise ValueError("Missing same-forward vocabulary head operands")
    if (any(fingerprint(tensors[name]) != op["tensors"][name] for name in names)
            or fingerprint(tensors["logits"]) != op["native_logits"]):
        raise ValueError("Vocabulary head sidecar disagrees with captured operands")
    native_input, shadow_input, weight_rows, right, left = (
        tensors[key] for key in ("prefill_head_input", "prefill_head_shadow_input",
                                  "prefill_head_weight_rows", "prefill_head_logits", "logits")
    )
    shape = op["weight_shape"]
    if (native_input.ndim != 1 or not native_input.numel()
            or any(t.dtype != torch.bfloat16 for t in (native_input, shadow_input, weight_rows))
            or not torch.equal(native_input, shadow_input) or weight_rows.shape != (2, len(native_input))
            or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
            or shape[1] != len(native_input) or op["weight_token_ids"] != [actual, expected]
            or left.ndim != 1 or left.shape != right.shape or len(left) > shape[0]
            or left.dtype != right.dtype or str(left.dtype) != readout["logits_dtype"]
            or not 0 <= min(actual, expected) <= max(actual, expected) < len(left)):
        raise ValueError("Vocabulary head operands or logit geometry changed")

    recomputed = dict(status="restored_reference_token", native_argmax=int(left.argmax()),
                      shadow_argmax=int(right.argmax()), reference_token=expected,
                      logits_changed_elements=int((left != right).sum()),
                      native_margin=float(left[actual].float() - left[expected].float()),
                      shadow_margin=float(right[actual].float() - right[expected].float()))
    if ((recomputed["native_argmax"], recomputed["shadow_argmax"]) != (actual, expected)
            or not recomputed["logits_changed_elements"] or any(op[key] != value for key, value in recomputed.items())):
        raise ValueError("Vocabulary head replay does not demonstrate the recorded token flip")
    return dict(witness_id=plan["witness_id"], sidecar_sha256=report["logits_sha256"],
                source_timing_sha256=plan["timing_sha256"], operator=HEAD_OPERATOR,
                native_rows=op["native_rows"], shadow_rows=op["shadow_rows"], coda_path_sha256=digest(path))


def verify_ouro_report(report, sidecar, plan, setup, records):
    """Admit flips at the attention-free readout of the exact archived Ouro batch."""
    import torch
    from safetensors.torch import load

    if (report["kind"], report["schema_version"], report["diagnostic_only"], report["plan"]) != (
            "ouro_native_ar_drift_replay", 2, True, plan):
        raise ValueError("Expected an untimed Ouro replay bound to this sealed timing case")
    if report["runtime_identity"] != {key: setup[key] for key in ("host", "gpu_uuid", "gpu")}:
        raise ValueError("Ouro replay is not on the original A800")
    if sha256(sidecar).hexdigest() != report["logits_sha256"]:
        raise ValueError("Ouro replay tensor digest mismatch")
    tensors = load(sidecar)
    used, evidence = set(), {}

    def tensor(name):
        used.add(name)
        return tensors[name]

    for group, observed in zip(plan["groups"], report["groups"], strict=True):
        case, samples = group["case_index"], group["samples"]
        outputs = observed["native_tokens"]
        if (observed["case_index"] != case or len(outputs) != setup["batch"]
                or any(len(out) != setup["tokens"] or any(type(t) is not int or t < 0 for t in out)
                       for out in outputs)
                or [digest(out) for out in outputs] != group["ar_output_sha256"]):
            raise ValueError("Ouro replay changed the archived batch output")
        readouts = observed["readouts"]
        if set(readouts) != {f"case{case}_row{w['request_row']}" for w in group["witnesses"]}:
            raise ValueError("Ouro replay did not preserve the case's witness set")
        for witness in group["witnesses"]:
            i, row = witness["index"], witness["request_row"]
            actual, expected = witness["actual"], witness["expected"]
            prompt, target = records[samples[row]]
            name = f"case{case}_row{row}"
            readout = readouts[name]
            slots = readout["logical_slots"]
            if (any(readout[k] != v for k, v in witness.items())
                    or token_difference(outputs[row], target) != {k: witness[k] for k in ("index", "actual", "expected")}
                    or digest((*prompt, *outputs[row][:i])) != witness["prefix_sha256"]
                    or len(slots) != len(prompt) + i or len(set(slots)) != len(slots)
                    or any(type(slot) is not int or not 0 <= slot < setup["arena"]["logical_kv_slots"] for slot in slots)
                    or digest(slots) != readout["logical_slots_sha256"]):
                raise ValueError("Ouro replay changed the first difference, prefix or KV route")
            op = readout["counterfactual"]
            operands = {k: tensor(f"case{case}_step{i}_{k}") for k in ("input", "weight", "native", "replacement")}
            x, weight, norm, replacement = operands.values()
            left, right = tensor(name), tensor(f"{name}_counterfactual")
            nrows = sum(len(records[s][0]) for s in samples) if i == 0 else len(samples)
            if (op["operator"] != "final_step_rmsnorm_cast_before_multiply"
                    or x.ndim != 2 or x.shape[0] != nrows or weight.shape != x.shape[-1:]
                    or norm.shape != x.shape or replacement.shape != x.shape
                    or any(v.dtype != torch.float16 for v in operands.values())
                    or left.ndim != 1 or left.shape != right.shape or left.dtype != right.dtype
                    or str(left.dtype) != readout["logits_dtype"]
                    or not 0 <= min(actual, expected) <= max(actual, expected) < len(left)):
                raise ValueError("Unexpected Ouro operator or tensor geometry")
            if set(op["norm_inputs"]) != {"input", "weight", "native"}:
                raise ValueError("Missing original Ouro RMSNorm operands")
            for key, value in operands.items():
                info = fingerprint(value)
                if key != "replacement" and any(info[f] != op["norm_inputs"][key][f]
                                                for f in ("shape", "dtype", "sha256")):
                    raise ValueError("Ouro sidecar disagrees with the captured norm inputs")
            for logits in (left, right):
                fingerprint(logits)
            native_token, alternate_token = int(left.argmax()), int(right.argmax())
            norm_delta, logit_delta = int((norm != replacement).sum()), int((left != right).sum())
            recomputed = dict(token=alternate_token, restored_hf_token=alternate_token == expected,
                              changed_token=alternate_token != actual, changed_norm_elements_in_batch=norm_delta,
                              changed_logit_elements=logit_delta,
                              native_minus_hf_logit=float(right[actual].float() - right[expected].float()))
            if (native_token != actual or readout["native_minus_hf_logit"] != float(left[actual].float() - left[expected].float())
                    or any(op[k] != v for k, v in recomputed.items()) or (logit_delta and not norm_delta)):
                raise ValueError("Ouro replay does not demonstrate its recorded logit outcome")
            if norm_delta and logit_delta and alternate_token == expected:
                key = witness["witness_id"]
                evidence[key] = dict(witness_id=key, sidecar_sha256=report["logits_sha256"],
                                     source_timing_sha256=plan["source_sha256"], operator=op["operator"])
    if used != set(tensors):
        raise ValueError("Unexpected tensors in Ouro replay")
    return evidence


def load_evidence(sources, timing, cases, records, config):
    """Use early sealed checkpoints only when their paired entries are a literal prefix."""
    evidence, cache, huginn_planners = {}, {}, {}
    for source_path, report_path in sources:
        source_path = source_path.resolve()
        if source_path not in cache:
            raw = source_path.read_bytes()
            source = decode_json_bytes(source_path, raw)
            if source["setup"] != timing["setup"] or source["pairs"] != timing["pairs"][:len(source["pairs"])]:
                raise ValueError("Replay timing source is not an exact prefix of this cell")
            cache[source_path] = source, sha256(raw).hexdigest()
        source, source_sha = cache[source_path]
        raw = report_path.read_bytes()
        report = decode_json_bytes(report_path, raw)
        sidecar = report_path.with_suffix(".logits.safetensors").read_bytes()
        if report["kind"] == "ouro_native_ar_drift_replay":
            from scripts.replay_ouro_ar_preflight import plan_drift_groups

            groups = report["plan"]["groups"]
            case = groups[0]["case_index"] if len(groups) == 1 else None
            plan = plan_drift_groups(source, source_sha, cases, records, config, case_index=case)
            verified = verify_ouro_report(report, sidecar, plan, source["setup"], records)
        elif report["kind"] == "huginn_native_ar_drift_replay":
            witness_id = report["plan"]["witness_id"]
            if source_path not in huginn_planners:
                huginn_planners[source_path] = witness_planner(source, source_sha, cases, records, config)
            plan = huginn_planners[source_path](witness_id=witness_id)
            operators = {key for key in report if key.endswith(("_counterfactual", "_screen"))}
            if operators == {"prefill_head_counterfactual"}:
                proof = verify_prefill_head_report(report, sidecar, plan, source["setup"], records)
            elif operators == {"norm_counterfactual"}:
                proof = verify_norm_report(report, sidecar, plan, records)
            else:
                raise ValueError("Expected exactly one Huginn operator intervention eligible for attribution")
            verified = {witness_id: proof}
        else:
            raise ValueError("Expected a sealed-timing operator replay, not an AR-only preflight")
        if evidence.keys() & verified.keys():
            raise ValueError("Select one replay proof per drift witness")
        replay_sha = sha256(raw).hexdigest()
        evidence.update({key: dict(row, replay_sha256=replay_sha) for key, row in verified.items()})
    return evidence


def summarize(timing, cases, records, methods, datasets, evidence, *, draws=1000, seed=20261125):
    if type(draws) is not int or draws < 2:
        raise ValueError("At least two bootstrap resamples are required")
    report = audit(timing, cases, records, methods, datasets)
    work = report["attribution_worklist"]
    by_id = {w["witness_id"]: w for w in work["pending"]}
    if any(key not in by_id or by_id[key]["comparison"] != "shared_ar_vs_hf" or row["witness_id"] != key
           or any(not _sha(row[f]) for f in ("replay_sha256", "source_timing_sha256", "sidecar_sha256"))
           for key, row in evidence.items()):
        raise ValueError("Evidence does not cover a common shared-AR witness in this cell")
    missing = [key for key in by_id if key not in evidence]
    if timing["status"] != "ok":
        status = "incomplete"
    elif work["multiple_ar_outcomes"]:
        status = "multiple_ar_outcomes"
    elif any(w["comparison"] == "method_vs_shared_ar" for w in by_id.values()):
        status = "method_review_required"
    elif missing:
        status = "unattributed"
    elif not by_id:
        status = "use_formal_pipeline"
    else:
        status = "ok"

    pairs, groups = {}, defaultdict(list)
    if status == "ok":
        pairs = {(p["method"], tuple(p["samples"]), p["repeat"]): p for p in timing["pairs"]}
        for case in cases:
            groups[case[0].split(":", 1)[0]].append(case)

    results = []
    for row, (method, dataset) in zip(report["results"], product(methods, datasets), strict=True):
        result = dict(row, performance=None)
        if status == "ok":
            arms = {"ar": [], "method": []}
            for case in groups[dataset]:
                trials = [pairs[method, case, r] for r in range(timing["setup"]["repeats"])]
                arms["ar"].append(_group(trials, "ar"))
                arms["method"].append(_group(trials, method))
            result["performance"] = _performance(arms, draws, seed)
        results.append(result)
    return dict(kind="shared_a800_attributed_drift_summary", schema_version=1, status=status,
                acceptance_tier="kernel_attributed_common_ar_drift", eligible_for_strict_matrix=False,
                setup=timing["setup"], execution_source_sha256=report["execution_source_sha256"],
                observed_pairs=report["observed_pairs"], expected_pairs=report["expected_pairs"],
                unresolved_witnesses=missing, evidence=[evidence[key] for key in by_id if key in evidence],
                bootstrap=dict(unit="frozen_case", draws=draws, seed=seed), results=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--timing", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--evidence", nargs=2, type=Path, action="append", default=[],
                     metavar=("SEALED_SOURCE_TIMING", "REPLAY_REPORT"))
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new attributed summary path")
    raw = args.timing.read_bytes()
    timing = decode_json_bytes(args.timing, raw)
    config = read_json(CONFIG)
    cases, records = load_cell(config, timing["setup"], args.assets, args.reference)
    evidence = load_evidence(args.evidence, timing, cases, records, config)
    report = summarize(timing, cases, records, config["speculative_methods"], config["datasets"], evidence)
    write_json(args.output, dict(report, timing_sha256=sha256(raw).hexdigest()))
    print(f"{report['status']}: {report['observed_pairs']}/{report['expected_pairs']} pairs, "
          f"{len(report['unresolved_witnesses'])} unresolved witnesses")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
