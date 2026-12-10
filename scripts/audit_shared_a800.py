"""Revalidate strict and kernel-attributed A800 artifacts against the frozen matrix."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import decode_json_bytes, digest, project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell, require_formal_timing, summarize_cell
from bench.recurrent.acceptance import KIND, SCHEMA_VERSION, expected_prompt_kv_reuse, matches_prompt_kv_proof, verify_correctness
from bench.recurrent.benchmark import correctness_methods
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import CONFIG, planned_cells, sha256_file


PROFILES = ("native-packloop", "unified-decode", "default")
CELL_FIELDS = ("workload", "model", "draft", "batch")
A800 = "NVIDIA A800-SXM4-80GB"
PREFLIGHT = "shared_a800_ar_preflight"
STATUSES = ("ok", "incomplete", "mismatch", "timing_ready", "correctness_running", "correctness_failed",
            "correctness_mismatch", "ar_passed", "ar_running", "ar_failed", "ar_mismatch",
            "kernel_attributed", "drift_pending", "missing")
ARM_METRICS = ("tokens_per_second", "decode_tokens_per_second", "ttft_ms", "tpot_ms", "peak_allocated_bytes")
PERFORMANCE_KEY = (*CELL_FIELDS, "method", "implementation")
PERFORMANCE_PROVENANCE = (
    "acceptance_tier", "baseline", "attention_profile", "dtype",
    "kv_layout", "shared_prompt_kv", "gpu_uuid", "commit", "execution_source_sha256", "timing_sha256", "tokens", "repeats",
)
PERFORMANCE_COUNTS = ("cases", "strict_pairs", "kernel_attributed_pairs")
ARM_FIELDS = tuple(f"{arm}_{metric}" for arm in ("ar", "method") for metric in ARM_METRICS)
PERFORMANCE_FIELDS = (
    *PERFORMANCE_KEY, "dataset", *PERFORMANCE_PROVENANCE, *PERFORMANCE_COUNTS, *ARM_FIELDS,
    *(f"{metric}_speedup{suffix}" for metric in ("batch", "decode") for suffix in ("", "_ci95_lo", "_ci95_hi")),
)
OVERALL_FIELDS = (*PERFORMANCE_KEY, *PERFORMANCE_PROVENANCE, "datasets", *PERFORMANCE_COUNTS, *ARM_FIELDS,
                  "batch_speedup", "decode_speedup")
MODEL_ENVIRONMENT_FIELDS = (
    "model_manifest_sha256", "backend_manifest_sha256", "dtype", "deterministic", "runtime",
    "ouro_checkpoint_rmsnorm_sha256",
)


def _key(setup):
    if type(setup["draft"]) is not int or type(setup["batch"]) is not int:
        raise ValueError("Cell draft and batch must be integers")
    return tuple(setup[k] for k in CELL_FIELDS)


def _profile(setup):
    native, unified = (setup.get(k, False) for k in ("native_packloop_attention", "unified_decode_attention"))
    if type(native) is not bool or type(unified) is not bool or native and unified:
        raise ValueError("Invalid attention profile")
    return "native-packloop" if native else "unified-decode" if unified else "default"


def _kv_regime(setup):
    arena = setup.get("arena")
    if not isinstance(arena, dict):
        raise ValueError("Missing A800 KV arena configuration")
    layout, shared = arena.get("layout"), arena.get("shared_prompt_kv")
    if (layout not in ("rectangular", "huginn_role_compact") or type(shared) is not bool
            or ((shared or layout == "huginn_role_compact") and setup["model"] != "huginn-3.5b")
            or (shared and (setup["workload"] != "historical" or setup.get("deterministic") is not True))):
        raise ValueError("Invalid A800 KV arena configuration")
    return dict(layout=layout, shared_prompt_kv=shared)


def _execution_source(setup):
    source = setup.get("code_sha256")
    if (not isinstance(source, dict) or not {"benchmark.py", "sglang_compat.py"} <= source.keys()
            or any(not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                   for value in source.values())):
        raise ValueError("Missing or invalid execution source fingerprints")
    return digest({k: v for k, v in source.items() if k != "a800_summary.py"})


def _model_environment(setup):
    return {name: setup.get(name) for name in MODEL_ENVIRONMENT_FIELDS}


def _load_artifacts(proof_path, timing_path):
    proof_bytes, timing_bytes = (path.read_bytes() for path in (proof_path, timing_path))
    proof_sha, timing_sha = (sha256(data).hexdigest() for data in (proof_bytes, timing_bytes))
    timing, proof = decode_json_bytes(timing_path, timing_bytes), json.loads(proof_bytes)
    return timing, proof, proof_sha, timing_sha


def _verify_strict_prefix(path, timing, summary, proof, proof_sha, cases, records, methods, datasets):
    raw = path.read_bytes()
    previous = decode_json_bytes(path, raw)
    earlier = summarize_cell(previous, proof, proof_sha, cases, records, methods, datasets)
    old, new = previous["pairs"], timing["pairs"]
    if (digest(previous["setup"]) != digest(timing["setup"])
            or len(old) > len(new) or digest(old) != digest(new[:len(old)])
            or (previous["status"] != "running"
                and (timing["status"] != previous["status"] or len(old) != len(new)))):
        raise ValueError("Previous strict timing is not a preserved sealed prefix of this cell")
    return dict(path=str(path), sha256=sha256(raw).hexdigest(), previous_pairs=earlier["observed_pairs"],
                appended_pairs=summary["observed_pairs"] - earlier["observed_pairs"],
                appended_strict_pairs=summary["strict_pairs"] - earlier["strict_pairs"])


def _pipeline_seal(directory):
    """Read a terminal strict pipeline without trusting its reported speedups."""
    raw = (directory / "pipeline.json").read_bytes()
    state = json.loads(raw)
    order = ("preflight", "calibration", "width", "correctness", "timing", "summary")
    names = tuple(row["name"] for row in state["completed"])
    if (state["status"] != "ok" or state["stage"] is not None or names[-3:] != order[-3:]
            or names != tuple(name for name in order if name in names)
            or names != tuple(step[0] for step in state["manifest"]["steps"])):
        raise ValueError("Expected a complete, sealed strict timing pipeline")
    paths = {name: directory / ("timing.json.gz" if name == "timing" else f"{name}.json")
             for name in names}
    hashes = {row["name"]: row["sha256"] for row in state["completed"]}
    for name in names[:-3]:
        if sha256_file(paths[name]) != hashes[name]:
            raise ValueError(f"Pipeline {name} digest mismatch")
    return dict(paths=paths, hashes=hashes, manifest=state["manifest"], sha256=sha256(raw).hexdigest())


def _verify_pipeline_identity(manifest, setup, label):
    fields = ("git_commit", "matrix_sha256", "code_sha256")
    if (manifest.get("gpu_uuid") != "GPU-" + setup["gpu_uuid"]
            or any(manifest.get(key) != setup[key] for key in fields)):
        raise ValueError(f"{label} identity differs from paired timing")


def _verify_packloop_bindings(manifest, hashes, setup, *stages):
    """Bind the calibrated inputs actually used by the benchmark to the receipt."""
    calibration = setup.get("packloop_adaptive", {})
    inputs = manifest.get("inputs", {})
    commands = {stage: args for stage, _, args in manifest["steps"] if stage in stages}
    for artifact, flag, field in (
        ("calibration", "--packloop-calibration", "calibration_sha256"),
        ("width", "--packloop-width-sweep", "width_sweep_sha256"),
    ):
        path = None
        for index, stage in enumerate(stages):
            args = commands[stage]
            positions = [i for i, arg in enumerate(args) if arg == flag]
            if len(positions) > 1 or positions and positions[0] + 1 == len(args):
                raise ValueError(f"Invalid PackLoop {artifact} arguments in pipeline")
            value = args[positions[0] + 1] if positions else None
            if value is not None and (not Path(value).is_absolute() or value.startswith("--")):
                raise ValueError(f"Invalid PackLoop {artifact} path in pipeline")
            if index and value != path:
                raise ValueError(f"Pipeline correctness and timing used different PackLoop {artifact} inputs")
            path = value
        expected = calibration.get(field)
        if artifact in hashes:
            bound = path is not None and Path(path).name == f"{artifact}.json" and path not in inputs
            matched = bound and expected == hashes[artifact]
        elif path is not None:
            matched = path in inputs and expected is not None and expected == inputs[path]
        else:
            matched = expected is None
        if not matched:
            raise ValueError(f"PackLoop {artifact} digest differs between pipeline and paired timing")


def _verify_pipeline_summary(seal, setup, summary, proof_sha, timing_sha):
    path = seal["paths"]["summary"]
    raw = path.read_bytes()
    hashes, manifest = seal["hashes"], seal["manifest"]
    if (hashes["correctness"], hashes["timing"], hashes["summary"]) != (
            proof_sha, timing_sha, sha256(raw).hexdigest()):
        raise ValueError("Pipeline correctness, timing, or summary digest mismatch")
    _verify_pipeline_identity(manifest, setup, "Pipeline")
    _verify_packloop_bindings(manifest, hashes, setup, "correctness", "timing")
    if summary["status"] != "ok" or digest(json.loads(raw)) != digest(dict(summary, timing_sha256=timing_sha)):
        raise ValueError("Pipeline summary differs from recomputed paired timing")
    return dict(path=str(path.parent / "pipeline.json"), sha256=seal["sha256"],
                summary_sha256=hashes["summary"])


def _verify_drift_pipeline(directory, setup, timing_status, timing_sha):
    """Bind the original terminal collection receipt to the bytes being audited."""
    path = directory / "pipeline.json"
    raw = path.read_bytes()
    state = json.loads(raw)
    manifest = state["manifest"]
    order = ("calibration", "width", "drift-timing")
    names = tuple(row["name"] for row in state["completed"])
    if (state["status"] != "ok" or timing_status != "ok" or state["stage"] is not None
            or names[-1:] != order[-1:] or names != tuple(name for name in order if name in names)
            or names != tuple(step[0] for step in manifest["steps"])):
        raise ValueError("Expected a complete, sealed drift timing pipeline")
    _verify_pipeline_identity(manifest, setup, "Drift pipeline")
    hashes = {row["name"]: row["sha256"] for row in state["completed"]}
    for row in state["completed"]:
        name = row["name"]
        observed = timing_sha if name == "drift-timing" else sha256_file(directory / f"{name}.json")
        if row["sha256"] != observed:
            raise ValueError(f"Drift pipeline {name} digest mismatch")
    _verify_packloop_bindings(manifest, hashes, setup, "drift-timing")
    return dict(path=str(path), sha256=sha256(raw).hexdigest())


def _token_match(row, field, same_hash, output_count, expected_count, expected=None):
    if field not in row:
        raise ValueError("Missing first token difference evidence")
    difference = row[field]
    if difference is None:
        if not same_hash or output_count != expected_count:
            raise ValueError("Token hash or count contradicts exact token match")
        return True
    index, actual, target = (difference[k] for k in ("index", "actual", "expected"))
    if (same_hash or type(index) is not int or not 0 <= index < max(output_count, expected_count)
            or actual == target or (actual is None) != (index >= output_count)
            or (target is None) != (index >= expected_count)
            or any(v is not None and (type(v) is not int or v < 0) for v in (actual, target))
            or (expected is not None and index < expected_count and target != expected[index])):
        raise ValueError("Invalid first token difference evidence")
    return False


def _verified_checks(report, setup, cases, records):
    status = report["status"]
    checked = report["cases"]
    arms = ("ar", *setup["methods"])
    if (not cases or len(checked) > len(cases)
            or (setup["cases_sha256"], setup["case_count"]) != (digest(cases), len(cases))):
        raise ValueError("Incorrect frozen correctness case coverage")
    if status in ("running", "failed"):
        payload = {key: value for key, value in report.items() if key != "checkpoint_sha256"}
        if (report.get("checkpoint_sha256") != _payload_digest(payload)
                or report.get("completed_cases") != len(checked)):
            raise ValueError("Corrupt correctness checkpoint")
    elif status not in ("ok", "mismatch") or len(checked) != len(cases):
        raise ValueError("Invalid terminal correctness artifact")

    passed = dict.fromkeys(arms, 0)
    hf_differences = dict.fromkeys(arms, 0)
    for case, group in zip(cases[:len(checked)], checked, strict=True):
        if tuple(group["samples"]) != case or set(group["arms"]) != set(arms) or "active_arm" in group:
            raise ValueError("Correctness checkpoint has unexpected case membership or arms")
        ar = group["arms"]["ar"]
        reused = expected_prompt_kv_reuse(setup, case, records)
        ar_strict = False
        for name in arms:
            result = group["arms"][name]
            if not matches_prompt_kv_proof(result, reused):
                raise ValueError("Incorrect prompt KV reuse evidence")
            hf_exact, ar_exact = True, True
            for i, (key, row, baseline) in enumerate(zip(case, result["requests"], ar["requests"], strict=True)):
                prompt, target = records[key]
                count, out = row["output_tokens"], row["output_sha256"]
                if ((row["request_id"], row["input_sha256"]) != (f"{key}/{i}", digest(prompt))
                        or type(count) is not int or not 0 <= count <= setup["tokens"]
                        or not isinstance(out, str) or len(out) != 64 or any(c not in "0123456789abcdef" for c in out)):
                    raise ValueError(f"Invalid correctness row for {key}")
                hf_match = _token_match(row, "first_hf_ar_difference", out == digest(target), count, len(target), target)
                hf_exact &= hf_match
                hf_differences[name] += not hf_match
                ar_exact &= _token_match(row, "first_shared_ar_difference", out == baseline["output_sha256"],
                                         count, baseline["output_tokens"])
            full_batch = (result["max_forward_requests"] == setup["batch"] and result["recurrent_forwards"] > 0
                          and (setup["batch"] == 1 or result["mixed_forwards"] > 0))
            strict = full_batch and hf_exact and ar_exact and (name == "ar" or ar_strict)
            for field, expected in (("full_batch", full_batch), ("hf_ar_match", hf_exact),
                                    ("shared_ar_match", ar_exact), ("strict_match", strict)):
                if result[field] is not expected:
                    raise ValueError(f"Inconsistent {field} evidence for {name}")
            if name == "ar":
                ar_strict = strict
            passed[name] += strict
    if status in ("ok", "mismatch") and (
        report["passed_cases_by_arm"] != passed or (status == "ok") != all(n == len(cases) for n in passed.values())
    ):
        raise ValueError("Terminal correctness status contradicts verified cases")
    return dict(expected_cases=len(cases), observed_cases=len(checked),
                passed_cases_by_arm=passed, hf_differing_requests_by_arm=hf_differences)


def _verify_check_prefix(path, proof, cases, records):
    raw = path.read_bytes()
    previous = json.loads(raw)
    if (previous["kind"], previous["schema_version"], digest(previous["setup"])) != (
        proof["kind"], proof["schema_version"], digest(proof["setup"])
    ):
        raise ValueError("Previous correctness checkpoint belongs to a different setup")
    _verified_checks(previous, proof["setup"], cases, records)
    old, new = previous["cases"], proof["cases"]
    if (len(old) > len(new) or digest(old) != digest(new[:len(old)])
            or (previous["status"] in ("ok", "mismatch") and proof["status"] != previous["status"])):
        raise ValueError("Previous correctness checkpoint is not a preserved sealed prefix of this cell")
    return dict(path=str(path), sha256=sha256(raw).hexdigest(),
                previous_cases=len(old), appended_cases=len(new) - len(old))


def _performance_rows(cell, summary, profile, source):
    setup = summary["setup"]
    strict = cell["status"] == "ok"
    if not strict and cell["status"] != "kernel_attributed":
        raise ValueError("Cannot export performance from a cell without accepted timing")
    metadata = {key: cell[key] for key in (*CELL_FIELDS, "baseline", "gpu_uuid", "commit")}
    metadata.update(
        acceptance_tier="strict" if strict else "kernel_attributed",
        attention_profile=profile, dtype=setup["dtype"], tokens=setup["tokens"], repeats=setup["repeats"],
        kv_layout=cell["kv_regime"]["layout"], shared_prompt_kv=cell["kv_regime"]["shared_prompt_kv"],
        execution_source_sha256=source, timing_sha256=cell["timing" if strict else "drift_timing"]["sha256"],
    )
    for result in summary["results"]:
        performance = result["performance"]
        if strict:
            cases, strict_pairs = result["cases"], result["strict_pairs"]
            attributed_pairs = 0
        else:
            strict_pairs, attributed_pairs = result["strict"], result["common_hf_drift"]
            cases, remainder = divmod(strict_pairs + attributed_pairs, setup["repeats"])
            if remainder or result["method_vs_shared_drift"]:
                raise ValueError("Cannot export a partially attributed case")
        row = dict(metadata, method=result["method"], dataset=result["dataset"], cases=cases,
                   implementation=setup["method_implementations"][result["method"]],
                   strict_pairs=strict_pairs, kernel_attributed_pairs=attributed_pairs)
        for arm in ("ar", "method"):
            row.update({f"{arm}_{metric}": performance["arms"][arm][metric] for metric in ARM_METRICS})
        for metric in ("batch", "decode"):
            ratio = performance["speedup"][metric]
            lo, hi = ratio["ci95"] if ratio["ci95"] is not None else (None, None)
            row.update({f"{metric}_speedup": ratio["value"], f"{metric}_speedup_ci95_lo": lo,
                        f"{metric}_speedup_ci95_hi": hi})
        yield row


def _overall_rows(rows, datasets):
    """Pool the per-case times of one already accepted cell, never the dataset ratios."""
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[name] for name in (*CELL_FIELDS, "method"))
        group = groups[key]
        if row["dataset"] in group:
            raise ValueError("Duplicate dataset in accepted cell")
        group[row["dataset"]] = row
    for group in groups.values():
        if group.keys() != set(datasets):
            raise ValueError("Cannot pool an incomplete dataset set")
        selected = [group[name] for name in datasets]
        overall = {name: selected[0][name] for name in (*PERFORMANCE_KEY, *PERFORMANCE_PROVENANCE)}
        if any(row[name] != value for row in selected for name, value in overall.items()):
            raise ValueError("Cannot pool datasets with different timing provenance")
        overall["datasets"] = ";".join(datasets)
        for name in PERFORMANCE_COUNTS:
            overall[name] = sum(row[name] for row in selected)
        cases = overall["cases"]
        for arm in ("ar", "method"):
            for metric in ("tokens_per_second", "decode_tokens_per_second"):
                field = f"{arm}_{metric}"
                if any(not isfinite(row[field]) or row[field] <= 0 for row in selected):
                    raise ValueError("Invalid throughput in accepted cell")
                # The token count per case is fixed within a cell and cancels.
                overall[field] = cases / fsum(row["cases"] / row[field] for row in selected)
            for metric in ("ttft_ms", "tpot_ms"):
                field = f"{arm}_{metric}"
                overall[field] = fsum(row["cases"] * row[field] for row in selected) / cases
            field = f"{arm}_peak_allocated_bytes"
            overall[field] = max(row[field] for row in selected)
        for metric, rate in (("batch", "tokens_per_second"), ("decode", "decode_tokens_per_second")):
            overall[f"{metric}_speedup"] = overall[f"method_{rate}"] / overall[f"ar_{rate}"]
        yield overall


def _write_performance_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(path=str(path), rows=len(rows), sha256=sha256_file(path))


def audit(config, assets, bundles, references, *, profile, checks=(), drift_cells=(),
          pipelines=(), drift_pipelines=(), strict_prefixes=(), check_prefixes=(), drift_prefixes=(),
          include_performance=False):
    planned = {_key(cell): dict(cell, status="missing") for cell in planned_cells(config)}
    model_signatures = {}
    model_sources = {}
    panel_kv_regimes = {}
    performance_rows = {}

    def locate(setup):
        key = _key(setup)
        if key not in planned or planned[key]["status"] != "missing":
            raise ValueError(f"Unknown or duplicate frozen matrix cell: {key}")
        if _profile(setup) != profile:
            raise ValueError(f"{key}: attention profile differs from {profile}")
        if setup["gpu"] != A800:
            raise ValueError(f"{key}: artifact was not produced on an {A800}")
        workload, model, _, _ = key
        reference = references.get(model) if workload == "independent" else None
        signature = _model_environment(setup)
        if model_signatures.setdefault(model, signature) != signature:
            raise ValueError(f"{key}: model checkpoint, runtime versions, or arithmetic differs across cells")
        source = _execution_source(setup)
        if model_sources.setdefault(model, source) != source:
            raise ValueError(f"{key}: execution source differs across cells")
        kv_regime = _kv_regime(setup)
        if panel_kv_regimes.setdefault((model, workload), kv_regime) != kv_regime:
            raise ValueError(f"{key}: KV layout or prompt KV sharing differs within the same model and workload")
        return key, reference, kv_regime

    strict_inputs = [(proof, timing, None) for proof, timing in bundles]
    for directory in pipelines:
        seal = _pipeline_seal(directory)
        strict_inputs.append((seal["paths"]["correctness"], seal["paths"]["timing"], seal))
    prefixes = {timing.resolve(): previous for timing, previous in dict(strict_prefixes).items()}
    if prefixes.keys() - {timing.resolve() for _, timing, _ in strict_inputs}:
        raise ValueError("Each strict prefix must belong to a registered strict timing file")
    proof_prefixes = {path.resolve(): previous for path, previous in dict(check_prefixes).items()}
    if proof_prefixes.keys() - ({path.resolve() for path in checks}
                                | {proof.resolve() for proof, _, _ in strict_inputs}):
        raise ValueError("Each correctness prefix must belong to a registered correctness file")

    def attach_check_prefix(path, proof, cases, records, cell):
        if previous := proof_prefixes.get(path.resolve()):
            if previous.resolve() == path.resolve():
                raise ValueError("Previous correctness evidence must be a separate snapshot")
            cell["correctness_prefix"] = _verify_check_prefix(previous, proof, cases, records)

    for proof_path, timing_path, seal in strict_inputs:
        timing, proof, proof_sha, timing_sha = _load_artifacts(proof_path, timing_path)
        setup = require_formal_timing(timing, proof_sha)
        key, reference, kv_regime = locate(setup)
        cases, records = load_cell(config, setup, assets, reference)
        summary = summarize_cell(
            timing, proof, proof_sha, cases, records, config["speculative_methods"], config["datasets"],
        )
        planned[key].update(
            status=summary["status"], expected_pairs=summary["expected_pairs"],
            observed_pairs=summary["observed_pairs"], strict_pairs=summary["strict_pairs"],
            gpu_uuid=setup["gpu_uuid"], commit=setup["git_commit"], kv_regime=kv_regime,
            correctness=dict(path=str(proof_path), sha256=proof_sha),
            timing=dict(path=str(timing_path), sha256=timing_sha),
        )
        attach_check_prefix(proof_path, proof, cases, records, planned[key])
        if seal is not None:
            planned[key]["pipeline"] = _verify_pipeline_summary(seal, setup, summary, proof_sha, timing_sha)
        if previous := prefixes.get(timing_path.resolve()):
            if previous.resolve() == timing_path.resolve():
                raise ValueError("Previous strict timing must be a separate snapshot")
            planned[key]["sealed_prefix"] = _verify_strict_prefix(
                previous, timing, summary, proof, proof_sha, cases, records,
                config["speculative_methods"], config["datasets"],
            )
        if include_performance and summary["status"] == "ok":
            performance_rows[key] = list(_performance_rows(planned[key], summary, profile, model_sources[key[1]]))
    drift_inputs = [(path, sources, None) for path, sources in drift_cells]
    drift_inputs.extend((directory / "drift-timing.json.gz", sources, directory)
                        for directory, sources in drift_pipelines)
    drift_prefixes = {timing.resolve(): previous for timing, previous in dict(drift_prefixes).items()}
    if drift_prefixes.keys() - {timing.resolve() for timing, _, _ in drift_inputs}:
        raise ValueError("Each drift prefix must refer to a registered drift timing file")
    for timing_path, sources, directory in drift_inputs:
        from scripts.audit_a800_drift_collection import describe_sealed_prefix
        from scripts.summarize_a800_attributed_drift import load_evidence, summarize

        payload = timing_path.read_bytes()
        timing_sha = sha256(payload).hexdigest()
        timing = decode_json_bytes(timing_path, payload)
        setup = timing["setup"]
        seal = None if directory is None else _verify_drift_pipeline(directory, setup, timing["status"], timing_sha)
        key, reference, kv_regime = locate(setup)
        cases, records = load_cell(config, setup, assets, reference)
        evidence = load_evidence(sources, timing, cases, records, config)
        summary = summarize(timing, cases, records, config["speculative_methods"], config["datasets"], evidence)
        attributed = summary["status"] == "ok"
        counts = {name: sum(row[name] for row in summary["results"])
                  for name in ("strict", "common_hf_drift", "method_vs_shared_drift")}
        planned[key].update(
            status="kernel_attributed" if attributed else "drift_pending", attribution_status=summary["status"],
            expected_pairs=summary["expected_pairs"], observed_pairs=summary["observed_pairs"],
            strict_pairs=counts["strict"], common_hf_drift_pairs=counts["common_hf_drift"],
            method_vs_shared_drift_pairs=counts["method_vs_shared_drift"],
            kernel_attributed_pairs=counts["common_hf_drift"] if attributed else 0,
            unresolved_witnesses=summary["unresolved_witnesses"], verified_witnesses=summary["evidence"],
            gpu_uuid=setup["gpu_uuid"], commit=setup["git_commit"], kv_regime=kv_regime,
            drift_timing=dict(path=str(timing_path), sha256=timing_sha),
            replay_sources=[dict(sealed_timing=str(source), replay=str(replay)) for source, replay in sources],
        )
        if seal is not None:
            planned[key]["pipeline"] = seal
        if previous := drift_prefixes.get(timing_path.resolve()):
            if previous.resolve() == timing_path.resolve():
                raise ValueError("Previous drift timing must be a separate snapshot")
            planned[key]["sealed_prefix"] = dict(path=str(previous), **describe_sealed_prefix(
                previous, timing, summary["results"], cases, records, config["speculative_methods"], config["datasets"],
            ))
        if include_performance and attributed:
            performance_rows[key] = list(_performance_rows(planned[key], summary, profile, model_sources[key[1]]))
    for path in checks:
        payload = path.read_bytes()
        proof = json.loads(payload)
        setup = proof["setup"]
        ar_only = proof["kind"] == PREFLIGHT
        methods = correctness_methods(config["speculative_methods"])
        if (proof["kind"] not in (PREFLIGHT, KIND) or proof["schema_version"] != SCHEMA_VERSION
                or setup["mode"] != ("ar_preflight" if ar_only else "correctness_only")
                or setup["repeats"] != 1 or setup["shared_ar_runs_per_case"] != 1
                or setup["hf_reference_role"] != "independent_token_reference"
                or setup["comparison"] != config["comparison"]
                or setup["methods"] != ([] if ar_only else methods)
                or ar_only and setup["planned_methods"] != methods):
            raise ValueError("Expected frozen AR or full-method correctness evidence")
        key, reference, kv_regime = locate(setup)
        cases, records = load_cell(config, dict(setup, repeats=config["repeats"]), assets, reference,
                                   ar_preflight=ar_only)
        coverage = _verified_checks(proof, setup, cases, records)
        if proof["status"] == "ok" and not ar_only:
            verify_correctness(proof, setup, cases, records)
        prefix = "ar" if ar_only else "correctness"
        status = ("ar_passed" if ar_only else "timing_ready") if proof["status"] == "ok" else f"{prefix}_{proof['status']}"
        planned[key].update(status=status, gpu_uuid=setup["gpu_uuid"], commit=setup["git_commit"], kv_regime=kv_regime,
                            evidence=dict(kind=proof["kind"], path=str(path), sha256=sha256(payload).hexdigest()),
                            **coverage)
        attach_check_prefix(path, proof, cases, records, planned[key])
    counts = Counter(cell["status"] for cell in planned.values())
    accepted = counts["ok"] + counts["kernel_attributed"]
    report = dict(schema_version=3, kind="shared_a800_matrix_coverage", matrix_sha256=sha256_file(CONFIG),
                  attention_profile=profile, execution_source_by_model=model_sources,
                  status="ok" if accepted == len(planned) else "incomplete", accepted_cells=accepted,
                  counts={state: counts[state] for state in STATUSES}, cells=list(planned.values()))
    if include_performance:
        report["performance_rows"] = [row for key in planned for row in performance_rows.get(key, ())]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--cell", action="append", nargs=2, metavar=("CORRECTNESS", "TIMING"), default=[])
    parser.add_argument("--pipeline", action="append", type=Path, default=[], metavar="DIRECTORY",
                        help="Completed strict runner directory; verifies stage hashes and recomputes summary")
    parser.add_argument("--strict-prefix", action="append", type=Path, nargs=2, default=[],
                        metavar=("TIMING", "PREVIOUS_TIMING"),
                        help="Reaudit a prior strict seal and require the registered timing file to preserve it")
    parser.add_argument("--check", action="append", type=Path, default=[],
                        help="AR preflight or correctness artifact for a cell without a timing bundle")
    parser.add_argument("--check-prefix", action="append", type=Path, nargs=2, default=[],
                        metavar=("CORRECTNESS", "PREVIOUS_CORRECTNESS"),
                        help="Reaudit and require preservation of a prior checkpoint of a registered correctness file")
    parser.add_argument("--drift-cell", action="append", type=Path, default=[], metavar="TIMING",
                        help="Raw drift timing; unproven or incomplete cells are not accepted")
    parser.add_argument("--drift-pipeline", action="append", type=Path, default=[], metavar="DIRECTORY",
                        help="Sealed drift runner directory; verifies stage hashes before checking replays")
    parser.add_argument("--drift-prefix", action="append", type=Path, nargs=2, default=[],
                        metavar=("TIMING", "PREVIOUS_TIMING"),
                        help="Require a registered drift timing file to preserve an audited earlier seal")
    parser.add_argument("--drift-evidence", action="append", type=Path, nargs=3, default=[],
                        metavar=("TIMING", "SEALED_SOURCE", "REPLAY"),
                        help="Operator replay for a registered drift timing file; verifies its tensor sidecar")
    parser.add_argument("--reference", action="append", nargs=2, metavar=("MODEL", "HF_JSONL"), default=[])
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--performance-csv", type=project_path,
                        help="Export per-method and per-dataset metrics only for completely accepted cells")
    parser.add_argument("--overall-csv", type=project_path,
                        help="Pool all frozen datasets per accepted cell and method, without confidence intervals")
    args = parser.parse_args()
    outputs = tuple(path for path in (args.output, args.performance_csv, args.overall_csv) if path is not None)
    if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
        parser.error("Choose new, distinct output paths for the audit and performance export")
    config = read_json(CONFIG)
    reference_paths = {model: Path(path).resolve() for model, path in args.reference}
    if len(reference_paths) != len(args.reference) or set(reference_paths) - config["models"].keys():
        parser.error("Use at most one independent reference per configured model")
    bundles = [(Path(proof).resolve(), Path(timing).resolve()) for proof, timing in args.cell]
    strict_prefixes = {timing.resolve(): previous.resolve() for timing, previous in args.strict_prefix}
    if len(strict_prefixes) != len(args.strict_prefix):
        parser.error("Specify at most one earlier seal for each strict timing file")
    check_prefixes = {path.resolve(): previous.resolve() for path, previous in args.check_prefix}
    if len(check_prefixes) != len(args.check_prefix):
        parser.error("Specify at most one earlier checkpoint for each correctness file")
    drift_paths = [path.resolve() for path in args.drift_cell]
    drift_dirs = [(path.resolve(), (path / "drift-timing.json.gz").resolve()) for path in args.drift_pipeline]
    all_drift_paths = set(drift_paths) | {path for _, path in drift_dirs}
    if len(all_drift_paths) != len(drift_paths) + len(drift_dirs):
        parser.error("Specify each drift timing file only once")
    drift_prefixes = {timing.resolve(): previous.resolve() for timing, previous in args.drift_prefix}
    if len(drift_prefixes) != len(args.drift_prefix):
        parser.error("Specify at most one earlier seal for each drift timing file")
    replay_inputs = defaultdict(list)
    for timing, source, replay in args.drift_evidence:
        timing = timing.resolve()
        if timing not in all_drift_paths:
            parser.error("Each --drift-evidence must refer to a registered drift timing file")
        replay_inputs[timing].append((source.resolve(), replay.resolve()))
    try:
        report = audit(config, args.assets, bundles, reference_paths, profile=args.profile,
                       checks=[path.resolve() for path in args.check],
                       drift_cells=[(path, replay_inputs[path]) for path in drift_paths],
                       pipelines=[path.resolve() for path in args.pipeline],
                       drift_pipelines=[(directory, replay_inputs[path]) for directory, path in drift_dirs],
                       strict_prefixes=strict_prefixes, check_prefixes=check_prefixes, drift_prefixes=drift_prefixes,
                       include_performance=args.performance_csv is not None or args.overall_csv is not None)
        rows = report.pop("performance_rows", None)
        pooled = list(_overall_rows(rows, config["datasets"])) if args.overall_csv is not None else None
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Matrix audit rejected an artifact: {error}\n")
    if args.performance_csv is not None:
        report["performance_export"] = _write_performance_csv(args.performance_csv, rows, PERFORMANCE_FIELDS)
    if args.overall_csv is not None:
        report["overall_export"] = _write_performance_csv(args.overall_csv, pooled, OVERALL_FIELDS)
    write_json(args.output, report)
    counts = report["counts"]
    print(f"{report['status']}: {report['accepted_cells']}/{len(report['cells'])} accepted "
          f"({counts['ok']} strict, {counts['kernel_attributed']} kernel-attributed); "
          f"{counts['drift_pending']} drift cells pending")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
