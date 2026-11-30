"""Summarize a complete A800 timing cell against verified frozen references."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean, median

from bench.common import decode_json_bytes, digest, project_path, read_json, write_json

from .acceptance import expected_prompt_kv_reuse, matches_prompt_kv_proof, verify_correctness
from .benchmark import correctness_methods, fixed_batches, timing_implementations
from .cell_checkpoint import _payload_digest
from .matrix import (
    CONFIG, HUGINN_INITIAL_STATE, historical_records, independent_batches, load_reference, matrix_sha_matches,
    sha256_file, verify_expanded_inputs, verify_reference_job,
)


def _number(value, *, positive=False):
    return (type(value) in (int, float) and isfinite(value)
            and (value > 0 if positive else value >= 0))


def _arm_valid(arm, expected, tokens):
    batch = len(expected)
    requests = arm["requests"]
    if (arm["output_tokens"], arm["decoded_tokens"]) != (batch * tokens, batch * (tokens - 1)):
        raise ValueError("Timed arm used a different token budget")
    if (len(requests) != batch or arm["max_forward_requests"] != batch
            or arm["recurrent_forwards"] < 1 or (batch > 1 and arm["mixed_forwards"] < 1)):
        raise ValueError("Timed arm is missing a full-batch forward")
    if not all(_number(arm[k], positive=True) for k in ("batch_seconds", "decode_seconds")):
        raise ValueError("Missing or invalid batch timing")
    if arm["decode_seconds"] > arm["batch_seconds"]:
        raise ValueError("Decode time exceeds batch time")
    if not _number(arm["peak_allocated_bytes"]):
        raise ValueError("Missing or invalid peak memory")
    exact = True
    for row, (name, input_sha, output_sha) in zip(requests, expected, strict=True):
        if (row["request_id"], row["input_sha256"], row["latency_scope"]) != (name, input_sha, "shared_engine"):
            raise ValueError("Timed request used a different input or latency scope")
        if not all(_number(row[k]) for k in ("ttft_seconds", "tpot_seconds")):
            raise ValueError("Missing or invalid request timing")
        exact &= row["first_hf_ar_difference"] is None and row["output_sha256"] == output_sha
    return exact


def _group(pairs, arm):
    runs = [pair["arms"][arm] for pair in pairs]

    def latency(field):
        return 1000 * mean(median(r["requests"][i][field] for r in runs)
                           for i in range(len(runs[0]["requests"])))

    return dict(
        seconds=median(r["batch_seconds"] for r in runs),
        decode_seconds=median(r["decode_seconds"] for r in runs),
        output_tokens=runs[0]["output_tokens"], decoded_tokens=runs[0]["decoded_tokens"],
        ttft_ms=latency("ttft_seconds"), tpot_ms=latency("tpot_seconds"),
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in runs),
    )


def _bootstrap(ar, spec, draws, seed):
    """Resample the same case indices for both arms; no independent replicas."""
    ratio = sum(ar) / sum(spec)
    if len(ar) < 2:
        return dict(value=ratio, ci95=None)
    rng = Random(seed)
    values = []
    for _ in range(draws):
        indices = rng.choices(range(len(ar)), k=len(ar))
        values.append(sum(ar[i] for i in indices) / sum(spec[i] for i in indices))
    values.sort()
    last = draws - 1
    return dict(value=ratio, ci95=[values[int(0.025 * last)], values[int(0.975 * last)]])


def _performance(arms, draws, seed):
    metrics = {}
    for name, groups in arms.items():
        n = len(groups)
        metrics[name] = dict(
            tokens_per_second=sum(g["output_tokens"] for g in groups) / sum(g["seconds"] for g in groups),
            decode_tokens_per_second=sum(g["decoded_tokens"] for g in groups) /
            sum(g["decode_seconds"] for g in groups),
            ttft_ms=sum(g["ttft_ms"] for g in groups) / n, tpot_ms=sum(g["tpot_ms"] for g in groups) / n,
            peak_allocated_bytes=max(g["peak_allocated_bytes"] for g in groups),
        )
    return dict(arms=metrics, speedup={
        field: _bootstrap([g[key] for g in arms["ar"]], [g[key] for g in arms["method"]], draws, seed)
        for field, key in (("batch", "seconds"), ("decode", "decode_seconds"))
    })


def require_formal_timing(timing, proof_sha):
    setup = timing.get("setup", {})
    if (timing.get("schema_version"), setup.get("mode"), setup.get("comparison"),
            setup.get("correctness_sha256")) != (2, "formal_paired_timing", "shared_ar", proof_sha):
        raise ValueError("Expected formal shared-AR timing and its exact correctness artifact")
    if timing.get("status") not in ("running", "ok", "mismatch"):
        raise ValueError("Unexpected formal timing status")
    return setup


def _verify_checkpoint(timing, pair_keys, cases, methods, repeats):
    if timing["status"] != "running":
        if "checkpoint_sha256" in timing or "completed_cases" in timing:
            raise ValueError("Terminal timing artifact still contains checkpoint metadata")
        return
    count = timing.get("completed_cases")
    if type(count) is not int or not 0 <= count <= len(cases):
        raise ValueError("Invalid timing checkpoint case count")
    payload = {key: value for key, value in timing.items() if key != "checkpoint_sha256"}
    if timing.get("checkpoint_sha256") != _payload_digest(payload):
        raise ValueError("Corrupt timing checkpoint")
    ordered = ((method, case, repeat) for case in cases[:count] for repeat in repeats for method in methods)
    if list(pair_keys) != list(ordered):
        raise ValueError("Timing checkpoint must contain an ordered prefix of complete cases")


def summarize_cell(timing, proof, proof_sha, cases, records, methods, datasets, *, draws=1000, seed=20261125):
    if type(draws) is not int or draws < 2:
        raise ValueError("At least two bootstrap resamples are required")
    setup = require_formal_timing(timing, proof_sha)
    implementations = timing_implementations(methods)
    if (setup["methods"], setup["method_implementations"], setup["cases_sha256"], setup["case_count"]) != (
        list(methods), implementations, digest(cases), len(cases),
    ):
        raise ValueError("Timing configuration does not cover the frozen cell")
    verified_setup = {k: v for k, v in setup.items() if k not in ("mode", "correctness_sha256",
                                                                "method_implementations")}
    verified_setup["methods"] = correctness_methods(methods)
    verify_correctness(proof, verified_setup, cases, records)

    groups = defaultdict(list)
    for case in cases:
        dataset = case[0].split(":", 1)[0]
        if dataset not in datasets or any(not key.startswith(f"{dataset}:") for key in case):
            raise ValueError("A frozen group must use one configured dataset")
        groups[dataset].append(case)
    if any(not groups[d] for d in datasets) or len(set(cases)) != len(cases):
        raise ValueError("Frozen cases need unique groups for every dataset")
    repeats = range(setup["repeats"])
    if not repeats:
        raise ValueError("Formal timing needs at least one repeat")
    expected = {case: [(f"{key}/{i}", digest(records[key][0]), digest(records[key][1]))
                       for i, key in enumerate(case)] for case in cases}
    reused_by_case = {case: expected_prompt_kv_reuse(setup, case, records) for case in cases}
    pairs, passing = {}, set()
    for pair in timing["pairs"]:
        method, case, repeat = pair["method"], tuple(pair["samples"]), pair["repeat"]
        key = method, case, repeat
        if method not in methods or case not in expected or type(repeat) is not int or repeat not in repeats or key in pairs:
            raise ValueError(f"Unexpected or duplicate timed pair: {key}")
        if (set(pair["arms"]) != {"ar", method}
                or list(pair["order"]) != (["ar", method] if repeat % 2 == 0 else [method, "ar"])):
            raise ValueError("Timed pair does not alternate the shared AR and method")
        if not all(matches_prompt_kv_proof(arm, reused_by_case[case]) for arm in pair["arms"].values()):
            raise ValueError(f"Timed pair lacks the expected prompt KV reuse proof for {case}")
        ar_exact, method_exact = (_arm_valid(pair["arms"][arm], expected[case], setup["tokens"])
                                  for arm in ("ar", method))
        if (ar_exact and method_exact and pair["strict_match"] is True and pair["shared_ar_match"] is True
                and pair["both_arms_hf_match"] is True and pair["first_shared_ar_difference"] == [None] * len(case)):
            passing.add(key)
        pairs[key] = pair
    _verify_checkpoint(timing, pairs, cases, methods, repeats)
    complete = len(pairs) == len(cases) * len(methods) * len(repeats)
    ready = timing["status"] == "ok" and complete and len(passing) == len(pairs)
    rows = []
    for method, dataset in product(methods, datasets):
        keys = list(product((method,), groups[dataset], repeats))
        row = dict(method=method, dataset=dataset, cases=len(groups[dataset]), expected_pairs=len(keys),
                   observed_pairs=sum(key in pairs for key in keys),
                   strict_pairs=sum(key in passing for key in keys), performance=None)
        if ready:
            arms = {"ar": [], "method": []}
            for case in groups[dataset]:
                trials = [pairs[method, case, repeat] for repeat in repeats]
                arms["ar"].append(_group(trials, "ar"))
                arms["method"].append(_group(trials, method))
            row["performance"] = _performance(arms, draws, seed)
        rows.append(row)
    return dict(schema_version=1, kind="shared_a800_cell_summary",
                status="ok" if ready else "incomplete" if not complete or timing["status"] == "running" else "mismatch",
                setup=setup, expected_pairs=len(cases) * len(methods) * len(repeats), observed_pairs=len(pairs),
                strict_pairs=len(passing), bootstrap=dict(unit="frozen_case", draws=draws, seed=seed), results=rows)


def load_cell(config, setup, assets, reference, *, ar_preflight=False):
    model, workload, batch, draft = (setup[k] for k in ("model", "workload", "batch", "draft"))
    spec = config["models"][model]
    unified = setup.get("unified_decode_attention", False)
    native_packloop = setup.get("native_packloop_attention", False)
    calibration = setup.get("packloop_adaptive", {}).get("calibration_identity", {})
    calibration_matches = ("packloop_adaptive" not in setup if ar_preflight else
                           native_packloop == bool(calibration.get("native_packloop_sha256")))
    if (not matrix_sha_matches(setup["matrix_sha256"], model, draft) or batch not in config["batch_sizes"]
            or draft not in spec["draft_depths"] or (setup["tokens"], setup["repeats"]) !=
            (config["tokens"], config["repeats"]) or setup["dtype"] != spec["dtype"]
            or unified and native_packloop
            or setup["deterministic"] != (spec["deterministic"] or unified or native_packloop)
            or not calibration_matches
            or setup["backend"] != "shared_eager_sglang_model_runner"
            or setup["canonical"] != config["canonical"] or setup["historical_references"] != spec["references"]):
        raise ValueError("Timing cell differs from the checked-in matrix")
    manifest = setup["model_manifest_sha256"]
    historical, _ = historical_records(config, assets, model, manifest)
    if workload == "historical" and reference is None:
        return fixed_batches(historical, batch, workload), historical
    if workload != "independent" or reference is None:
        raise ValueError("Supply --reference only for an independent cell")
    if (sha256_file(reference), sha256_file(reference.with_suffix(".job.json")), setup["cohort_sha256"]) != (
        setup["reference_sha256"], setup["reference_job_sha256"], config["independent_cohort_sha256"],
    ):
        raise ValueError("Expanded reference or cohort differs from the timed cell")
    job = verify_reference_job(reference, model, spec["dtype"], config["tokens"])
    records = load_reference(reference, model, manifest, config["tokens"], job_id=job["id"],
                             initial_state=HUGINN_INITIAL_STATE if model == "huginn-3.5b" else None)
    verify_expanded_inputs(config, job, records, model)
    return independent_batches(records, historical, config["datasets"],
                               config["independent_samples_per_dataset"], batch), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--timing", required=True, type=Path)
    parser.add_argument("--correctness", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", required=True, type=project_path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new summary path")
    timing_bytes, proof_bytes = args.timing.read_bytes(), args.correctness.read_bytes()
    timing = decode_json_bytes(args.timing, timing_bytes)
    proof_sha = sha256(proof_bytes).hexdigest()
    setup = require_formal_timing(timing, proof_sha)
    config = read_json(CONFIG)
    cases, records = load_cell(config, setup, args.assets, args.reference)
    report = summarize_cell(timing, json.loads(proof_bytes), proof_sha,
                            cases, records, config["speculative_methods"], config["datasets"])
    report["timing_sha256"] = sha256(timing_bytes).hexdigest()
    write_json(args.output, report)
    print(f"{report['status']}: {report['strict_pairs']}/{report['expected_pairs']} strict pairs")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
