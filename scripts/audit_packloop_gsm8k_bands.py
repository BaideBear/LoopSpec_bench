"""Verify the A800 PackLoop BF16 single-pass bands against their frozen queues."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from bench.common import decode_json_bytes, digest, project_path, read_json, write_json
from bench.recurrent.matrix import CONFIG, OURO_DEPTH, sha256_file
from bench.recurrent.packloop_calibration import layout_costs
from bench.recurrent.packloop_controls import PAPER_CONTROLS, PAPER_WAVEFRONT_TAIL
from bench.recurrent.packloop_width import WIDTHS, verify_gsm8k_width
from scripts.audit_shared_a800 import A800
from scripts.freeze_packloop_gsm8k import CONCURRENCIES, CONTEXTS, MODEL_KEYS, OUTPUT_TOKENS
from scripts.run_packloop_gsm8k_band import plan_band
from scripts.run_packloop_gsm8k_hf import load_workload, reference_setup
from scripts.run_packloop_gsm8k_pair import QUEUE_TOKEN_EVIDENCE, TIMING_SCOPES, differences
from scripts.run_shared_a800_cell import CAPACITY_PREFIX, stage_failure


DEVICE_BYTES = 80 * 2**30
KIND = "packloop-gsm8k-a800-single-pass-band"
CSV_FIELDS = ("model", "context", "batch", "status", "stage", "failure_kind", "signal", "requests",
              "ar_tokens_per_second", "packloop_tokens_per_second", "speedup_vs_shared_ar", "gpu_uuid", "commit",
              "receipt_sha256", "pair_sha256", "runtime_kv_bytes", "calibration_kv_bytes",
              "paper_controls_status", "fastest_paper_baseline", "speedup_vs_fastest_paper_baseline",
              "queue_token_evidence", "sglang_memory_fraction", "wavefront_tail_slots_per_request")


def fingerprint(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def summarize_grid(rows):
    statuses = Counter(row["status"] for row in rows)
    pending = statuses["missing"] + statuses["planned"]
    evidence = Counter(row["queue_token_evidence"] for row in rows if row["status"] == "ok")
    summary = dict(load_points=len(rows), pending_load_points=pending, statuses=dict(statuses),
                   accepted_output_evidence=dict(evidence))
    for field in ("speedup_vs_shared_ar", "speedup_vs_fastest_paper_baseline"):
        values = [row[field] for row in rows if row["status"] == "ok" and positive(row.get(field))]
        summary[field] = dict(audited_load_points=len(values),
                              median_speedup=median(values) if values and not pending else None,
                              faster_load_points=sum(value > 1 for value in values) if not pending else None)
    return summary


def verify_queue_evidence(evidence, setup, requests, arms, drifts):
    if requests is None or digest([(r.request_id, r.prompt) for r in requests]) != setup["input_sha256"]:
        raise ValueError("Token evidence needs the same frozen request order and inputs")
    ar = evidence["ar"]
    overrides = evidence["overrides"]
    ids = {request.request_id: request.prompt for request in requests}
    if (evidence["schema"] != QUEUE_TOKEN_EVIDENCE or len(ids) != setup["request_count"]
            or not isinstance(ar, dict) or ar.keys() != ids.keys() or not isinstance(overrides, dict)
            or overrides.keys() != arms.keys() - {"ar"} or digest(ar) != arms["ar"]["output_sha256"]):
        raise ValueError("Queue output evidence differs from the frozen requests or shared AR")
    ar = {rid: ar[rid] for rid in ids}

    def valid(tokens):
        return (isinstance(tokens, (list, tuple)) and len(tokens) == OUTPUT_TOKENS
                and all(type(t) is int and t >= 0 for t in tokens))

    if any(not valid(tokens) for tokens in ar.values()):
        raise ValueError("Shared AR token evidence has an invalid output budget or token")
    witnesses = []
    for arm, changed in overrides.items():
        if not isinstance(changed, dict) or any(
            rid not in ar or not valid(tokens) or list(ar[rid]) == list(tokens) for rid, tokens in changed.items()
        ):
            raise ValueError(f"Invalid divergent request token evidence for {arm}")
        actual = ar | changed
        measured = differences(actual, None, ar)
        if digest(actual) != arms[arm]["output_sha256"] or measured != drifts[arm]:
            raise ValueError(f"Output fingerprint or first divergence differs from the token evidence for {arm}")
        for row in measured:
            rid = row["request_id"]
            first = row["first_shared_ar_difference"]
            witnesses.append(dict(
                method=arm, request_id=rid, input_sha256=digest(ids[rid]),
                prefix_sha256=digest((*ids[rid], *ar[rid][:first["index"]])),
                first_difference=first, ar_token_ids=ar[rid], method_token_ids=actual[rid],
            ))
    return witnesses


def verify_pair(report, setup, batch, manifest, *, paper_baselines=False, memory_fraction=None,
                wavefront_tail=0, requests=None, worklist=None):
    """Recompute a backlogged ratio and any separately requested schedule controls."""
    count = setup["request_count"]
    identity = report["identity"]
    arena = dict(mapping_rows=batch * min(OURO_DEPTH * 8, OUTPUT_TOKENS - 1),
                 logical_kv_slots=batch * (setup["context"] + OUTPUT_TOKENS + wavefront_tail))
    if memory_fraction is not None:
        arena["sglang_memory_fraction"] = memory_fraction
    if wavefront_tail:
        arena["wavefront_tail_slots_per_request"] = wavefront_tail
    if ((report["kind"], report["schema_version"], report["fixed_a800_matrix"], report["references"],
         report["setup"], report["concurrency"], report["timed_pairs_requested"], report["reference_role"],
         report["timing_scope"], report["correctness"], report["git_commit"],
         report["paired_end_to_end_speedup"]) != (
            "packloop-gsm8k-closed-queue-single-pass-v2", 1, False, [], setup, batch, 1, "same_gpu_sglang_ar",
            TIMING_SCOPES["backlogged"], {}, manifest["git_commit"], None)
            or not fingerprint(report["driver_sha256"])
            or (identity["model"], identity["model_manifest_sha256"], identity["dtype"], identity["gpu"],
                identity["gpu_uuid"], identity["attention_backend"], identity["page_size"],
                identity["deterministic"], identity["loopspec_commit"]) != (
                    setup["model"], setup["model_manifest_sha256"], "torch.bfloat16", A800,
                    manifest["gpu_uuid"].removeprefix("GPU-"), "triton", 1, True, manifest["upstream"]["loopspec"])
            or not fingerprint(identity["native_packloop_sha256"])
            or report["arena"] != arena
            or len(report["pairs"]) != 1):
        raise ValueError("Pair differs from the frozen same-GPU BF16 protocol")
    pair, = report["pairs"]
    if (type(pair["repeat"]) is not int or pair["repeat"] != 0 or pair["order"] != ["ar", "packloop"]
            or set(pair["arms"]) != {"ar", "packloop"}
            or not isinstance(pair["differences"], list)):
        raise ValueError("Expected exactly one shared AR and PackLoop timed pair")

    arms = dict(pair["arms"])
    control = report.get("paper_schedule_controls")
    if paper_baselines:
        if (not isinstance(control, dict) or control["execution_order"] != ["ar", *PAPER_CONTROLS, "packloop"]
                or set(control["arms"]) != set(PAPER_CONTROLS) or set(control["differences"]) != set(PAPER_CONTROLS)):
            raise ValueError("Paper schedule controls are missing or reordered")
        arms.update(control["arms"])
    elif "paper_schedule_controls" in report:
        raise ValueError("Paper schedule controls were not requested")
    rates = {}
    for arm, packet in arms.items():
        window = packet["backlogged"]
        start, end, refills, tokens = (window[key] for key in (
            "admitted_at_start", "admitted_at_end", "refill_first_tokens", "output_tokens",
        ))
        seconds = window["seconds"]
        if ((packet["output_tokens"], packet["max_forward_requests"]) != (count * OUTPUT_TOKENS, batch)
                or not fingerprint(packet["output_sha256"])
                or type(packet["recurrent_forwards"]) is not int or packet["recurrent_forwards"] < 1
                or type(packet["mixed_forwards"]) is not int
                or not int(batch > 1) <= packet["mixed_forwards"] <= packet["recurrent_forwards"]
                or window["full_forward_observed"] is not True
                or any(type(n) is not int for n in (start, end, refills, tokens))
                or not (start == batch < end < count and refills == end - start < tokens <= end * OUTPUT_TOKENS)
                or not positive(seconds) or not positive(window["tokens_per_second"])
                or not isclose(window["tokens_per_second"], tokens / seconds, rel_tol=1e-12)):
            raise ValueError(f"Missing full-batch refill, token budget or valid timing: {arm}")
        rates[arm] = tokens / seconds

    exact = pair["arms"]["ar"]["output_sha256"] == pair["arms"]["packloop"]["output_sha256"]
    ratio = report["paired_backlogged_throughput_ratio"]
    if (pair["strict_match"] is not exact or bool(pair["differences"]) == exact
            or report["status"] != ("ok" if exact else "mismatch")):
        raise ValueError("Output fingerprints and paired verdict disagree")
    result = {}
    all_drifts = {"packloop": pair["differences"]}
    if paper_baselines:
        checks = []
        for arm in PAPER_CONTROLS:
            same = arms["ar"]["output_sha256"] == arms[arm]["output_sha256"]
            drift = control["differences"][arm]
            if not isinstance(drift, list) or bool(drift) == same:
                raise ValueError(f"Paper-control output fingerprint and verdict disagree: {arm}")
            checks.append(same)
        eligible = exact and all(checks)
        winner = max(("ar", *PAPER_CONTROLS), key=rates.get) if eligible else None
        reported = control["throughput_ratio"]
        if (control["status"] != ("ok" if eligible else "mismatch") or control["fastest_baseline"] != winner
                or (reported is not None and not positive(reported)) or (reported is not None) != eligible
                or eligible and not isclose(reported, rates["packloop"] / rates[winner], rel_tol=1e-12)):
            raise ValueError("Paper-control verdict or best-scheduler rate differs from the raw arms")
        result.update(paper_controls_status=control["status"], fastest_paper_baseline=winner,
                      speedup_vs_fastest_paper_baseline=rates["packloop"] / rates[winner] if eligible else None)
        all_drifts.update(control["differences"])
    if "queue_token_evidence" in report:
        witnesses = verify_queue_evidence(report["queue_token_evidence"], setup, requests, arms, all_drifts)
        result["queue_token_evidence"] = "verified"
        if worklist is not None:
            worklist.extend(witnesses)
    else:
        result["queue_token_evidence"] = "fingerprint_only"
    if not exact:
        if ratio is not None:
            raise ValueError("Mismatched pair reported a speedup")
        return result
    recomputed = rates["packloop"] / rates["ar"]
    if not positive(ratio) or not isclose(ratio, recomputed, rel_tol=1e-12):
        raise ValueError("Reported speedup differs from the raw backlogged timings")
    return dict(result, ar_tokens_per_second=rates["ar"], packloop_tokens_per_second=rates["packloop"],
                speedup_vs_shared_ar=recomputed)


def pipeline(path, steps, inputs, uuid, matrix_sha, expected_sha=None):
    raw = (path / "pipeline.json").read_bytes()
    if expected_sha is not None and sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Pipeline receipt changed: {path}")
    state = decode_json_bytes(path / "pipeline.json", raw)
    manifest = state["manifest"]
    stages = [name for name, _, _ in steps]
    completed = [entry["name"] for entry in state["completed"]]
    if (manifest["steps"], manifest["inputs"], manifest["gpu_uuid"], manifest["matrix_sha256"]) != (
        steps, inputs, uuid, matrix_sha,
    ) or completed != stages[:len(completed)]:
        raise ValueError(f"Pipeline identity or stage prefix differs: {path}")
    artifacts = {row["name"]: row["sha256"] for row in state["completed"]}
    status, stage = state["status"], state["stage"]
    if status == "ok" and stage is None and completed == stages:
        pass
    elif status in ("mismatch", "failed") and stages[len(completed):len(completed) + 1] == [stage]:
        if status == "mismatch":
            artifacts[stage] = state["artifact_sha256"]
        else:
            failure = state.get("failure", {"kind": "stage_error"})
            offset = failure.get("log_offset", 0)
            rc = state["exit_code"]
            if type(rc) is not int or type(offset) is not int or offset < 0:
                raise ValueError(f"Pipeline failure evidence changed: {path}")
            observed = stage_failure(path / f"{stage}.log", offset, rc)
            # Bands create each stage directory once and open its log exclusively.
            legacy = (failure == {"kind": "stage_error"} and rc > 0
                      and observed["kind"] in ("kv_capacity_rejected", "cuda_oom"))
            if failure != observed and not legacy:
                raise ValueError(f"Pipeline failure evidence changed: {path}")
            if legacy:
                state["failure"] = observed
    else:
        raise ValueError(f"Pipeline is not a sealed outcome: {path}")
    for name, checksum in artifacts.items():
        if sha256_file(path / f"{name}.json") != checksum:
            raise ValueError(f"Pipeline artifact changed: {path / (name + '.json')}")
    return state, artifacts, sha256(raw).hexdigest()


def pair_kv_failure_phase(directory, state):
    """Identify an interrupted paper pair from its sealed receipt and traceback."""
    failure = state.get("failure", {})
    if (state["status"] != "failed" or state["stage"] != "pair" or state["exit_code"] != 1
            or state["completed"] or (directory / "pair.json").exists()
            or failure.get("kind") != "kv_capacity_rejected"
            or "Ouro KV arena exhausted:" not in failure.get("signal", "")):
        return None
    trace = (directory / "pair.log").read_bytes()
    if sha256(trace).hexdigest() != failure["log_sha256"]:
        raise ValueError("Original paper failure log differs from its receipt")
    phases = [phase for phase, call in (
        ("warmup", b'run(arm, False, requests[:concurrency], "end-to-end")'),
        ("timed", b"outputs[arm], raw[arm] = run(arm, False)"),
    ) if call in trace]
    return phases[0] if len(phases) == 1 else None


def verify_pair_retry(original, retry, state, receipt_sha, steps, inputs, uuid, matrix_sha, *, phase):
    if original == retry or pair_kv_failure_phase(original, state) != phase:
        expected = "untimed warmup" if phase == "warmup" else "formal timing"
        raise ValueError(f"A paper retry requires a sealed KV failure during {expected} without a completed pair")
    replacement, artifacts, checksum = pipeline(retry, steps, inputs, uuid, matrix_sha)
    if replacement["manifest"]["upstream"] != state["manifest"]["upstream"]:
        raise ValueError("Paper retry used different upstream pins")
    history = dict(path=str(original), receipt_sha256=receipt_sha, failure=state["failure"], phase=phase)
    return replacement, artifacts, checksum, history


def verify_band(directory, assets, cohort, cohort_sha, config, matrix_sha, *, worklist=None,
                warmup_retries=(), timed_retries=()):
    band = read_json(directory / "band.json")
    model, context, uuid = (band[key] for key in ("model", "context", "gpu_uuid"))
    if ((band["kind"], band["schema_version"], band["device_bytes"], band["cohort_sha256"]) !=
        (KIND, 1, DEVICE_BYTES, cohort_sha) or model not in MODEL_KEYS or context not in CONTEXTS
            or not uuid.startswith("GPU-") or not band["cells"] or band["cells"][-1]["batch"] not in CONCURRENCIES):
        raise ValueError(f"Unexpected A800 band: {directory}")
    if "paper_baselines" in band and band["paper_baselines"] is not True:
        raise ValueError("Invalid paper baseline selector in band receipt")
    paper_baselines = band.get("paper_baselines", False)
    memory_fraction = band.get("sglang_memory_fraction")
    wavefront_tail = band.get("wavefront_tail_slots_per_request", 0)
    if "sglang_memory_fraction" in band and memory_fraction is None:
        raise ValueError("Invalid SGLang memory fraction in band receipt")
    if "wavefront_tail_slots_per_request" in band and wavefront_tail == 0:
        raise ValueError("Invalid WaveFront tail reserve in band receipt")
    plan = plan_band(assets, cohort, cohort_sha, model, context, band["cells"][-1]["batch"], DEVICE_BYTES, directory,
                     paper_baselines=paper_baselines, memory_fraction=memory_fraction, wavefront_tail=wavefront_tail)
    retries = {original: (retry, phase) for phase, items in (("warmup", warmup_retries), ("timed", timed_retries))
               for original, retry in items}
    if len(retries) != len(warmup_retries) + len(timed_retries):
        raise ValueError("Select one recovery per original paper cell")
    if retries and (not paper_baselines or wavefront_tail):
        raise ValueError("Paper retries require the original unreserved WaveFront arena")
    reserve = plan_band(assets, cohort, cohort_sha, model, context, band["cells"][-1]["batch"], DEVICE_BYTES, directory,
                        paper_baselines=True, wavefront_tail=PAPER_WAVEFRONT_TAIL)["cells"] if retries else ()
    reserved_bytes = {cell["batch"]: cell["runtime_kv_bytes"] for cell in reserve if cell["status"] == "planned"}
    if any(band[key] != value for key, value in plan.items() if key != "cells"):
        raise ValueError(f"Band plan differs from the frozen protocol: {directory}")
    eligible = [row for row in plan["cells"] if row["status"] == "planned"]
    groups = {i: load_workload(assets, cohort, cohort_sha, model, context, i)
              for i in (eligible[-1]["sample_sets"] if eligible else (0,))}
    if band["model_inputs_sha256"] != {str(i): digest([(r.request_id, r.prompt) for r in group])
                                       for i, (_, group) in groups.items()}:
        raise ValueError("Frozen queue hashes differ from the band")

    rows = []
    for row, expected in zip(band["cells"], plan["cells"], strict=True):
        if (any(row[key] != value for key, value in expected.items() if key != "status")
                or (row["status"] == "kv_capacity_precheck") != (expected["status"] == "kv_capacity_precheck")):
            raise ValueError("Band row differs from its frozen batch, inputs or capacity")
        result = dict(model=model, context=context, batch=row["batch"], requests=row["requests"],
                      status=row["status"], gpu_uuid=uuid, runtime_kv_bytes=row["runtime_kv_bytes"],
                      calibration_kv_bytes=row["calibration_kv_bytes"])
        if memory_fraction is not None:
            result["sglang_memory_fraction"] = memory_fraction
        tail = wavefront_tail
        if tail:
            result["wavefront_tail_slots_per_request"] = tail
        rows.append(result)
        if row["status"] in ("planned", "kv_capacity_precheck"):
            continue
        tuning = directory / "tuning"
        inputs = {str(cohort): cohort_sha}
        tuning_only = row["status"] == "tuning_failed"
        tune, tuning_artifacts, tune_sha = pipeline(tuning, plan["tuning_steps"], inputs, uuid, matrix_sha,
                                                    row.get("receipt_sha256") if tuning_only else None)
        if tuning_only and tune["status"] in ("failed", "mismatch"):
            if row["failure_stage"] != tune["stage"]:
                raise ValueError("Band points at a different failed tuning stage")
            state, receipt_sha = tune, tune_sha
        elif not tuning_only and tune["status"] == "ok" and row["status"] in ("ok", "mismatch", "failed"):
            path = directory / f"b{row['batch']}"
            inputs |= {str(tuning / f"{name}.json"): checksum for name, checksum in tuning_artifacts.items()}
            state, artifacts, receipt_sha = pipeline(path, expected["steps"], inputs, uuid, matrix_sha,
                                                      row["receipt_sha256"])
            if state["status"] != row["status"] or any(state["manifest"][key] != tune["manifest"][key]
                                                      for key in ("upstream", "git_commit", "driver_sha256")):
                raise ValueError("Band and pair disagree on run identity or status")
        else:
            raise ValueError("Band timing was not gated by its tuning receipt")
        if not tuning_only and (recovery := retries.pop(path, None)) is not None:
            retry, phase = recovery
            if row["batch"] not in reserved_bytes:
                raise ValueError("The shared WaveFront reserve exceeds this GPU's capacity precheck")
            state, artifacts, receipt_sha, history = verify_pair_retry(
                path, retry, state, receipt_sha, expected["steps"], inputs, uuid, matrix_sha, phase=phase,
            )
            path, tail = retry, PAPER_WAVEFRONT_TAIL
            result[f"original_{phase}_failure"] = history
            result.update(status=state["status"],
                          runtime_kv_bytes=reserved_bytes[row["batch"]], wavefront_tail_slots_per_request=tail)
        result.update(commit=state["manifest"]["git_commit"], receipt_sha256=receipt_sha)
        if state["status"] == "failed" or tuning_only:
            failure = state.get("failure") or {}
            result.update(stage=state["stage"], failure_kind=failure.get("kind"), signal=failure.get("signal"))
            if failure.get("kind") not in (None, "stage_error"):
                result.update(status=failure["kind"])
            continue
        pair_path = path / "pair.json"
        raw = pair_path.read_bytes()
        if sha256(raw).hexdigest() != artifacts["pair"]:
            raise ValueError("Pair changed during audit")
        report = decode_json_bytes(pair_path, raw)
        idx = row["sample_sets"]
        model_manifest = groups[idx[0]][0]
        requests = [request for i in idx for request in groups[i][1]]
        setup = reference_setup(model, model_manifest, context, idx[0], cohort_sha, requests)
        setup.pop("sample_set")
        setup["sample_sets"] = idx
        if (len({r.request_id for r in requests}) != row["requests"]
                or report["status"] != state["status"]
                or report["calibration_sha256"] != tuning_artifacts["calibration"]
                or report["width_sweep_sha256"] != tuning_artifacts["width"]):
            raise ValueError("Pair does not bind the complete frozen queue and its tuning")
        args = dict(identity=report["identity"], depth=OURO_DEPTH, draft_depth=1, block=8)
        costs = layout_costs(read_json(tuning / "calibration.json"), require_measured_layouts=True, **args)["packed"]
        costs.require_coverage(row["batch"], context, context + OUTPUT_TOKENS - 1, WIDTHS)
        cutoff = verify_gsm8k_width(read_json(tuning / "width.json"), report["identity"], row["batch"], context,
                                    config, calibration_sha=tuning_artifacts["calibration"])
        if report["narrow_at"] != cutoff:
            raise ValueError("Pair did not use the verified held-out width cutoff")
        witnesses = [] if worklist is not None else None
        result.update(pair_sha256=artifacts["pair"], **verify_pair(
            report, setup, row["batch"], state["manifest"], paper_baselines=paper_baselines,
            memory_fraction=memory_fraction, wavefront_tail=tail, requests=requests, worklist=witnesses,
        ))
        if worklist is not None and (witnesses or report["status"] == "mismatch"
                                     or result.get("paper_controls_status") == "mismatch"):
            has_tokens = result.get("queue_token_evidence") == "verified"
            worklist.append(dict(model=model, context=context, batch=row["batch"], sample_sets=idx,
                                 gpu_uuid=uuid, pair_sha256=artifacts["pair"], witnesses=witnesses if has_tokens else None))
    if retries:
        raise ValueError("Paper retry has no matching failed pair in this band")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--band", type=Path, action="append", default=[])
    parser.add_argument("--warmup-retry", type=Path, nargs=2, action="append", default=[], metavar=("ORIGINAL", "RETRY"))
    parser.add_argument("--timed-retry", type=Path, nargs=2, action="append", default=[], metavar=("ORIGINAL", "RETRY"))
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--csv", type=project_path)
    parser.add_argument("--mismatch-worklist", type=project_path)
    args = parser.parse_args()
    paths = [p for p in (args.output, args.csv, args.mismatch_worklist) if p is not None]
    if any(p.exists() for p in paths) or len(set(paths)) != len(paths):
        parser.error("Choose new and distinct audit paths")
    assets, cohort, cohort_sha = args.assets.resolve(), args.cohort.resolve(), args.cohort_sha256
    try:
        if sha256_file(cohort) != cohort_sha:
            raise ValueError("Frozen cohort file hash differs")
        config, matrix_sha = read_json(CONFIG), sha256_file(CONFIG)
        received = {}
        worklist = [] if args.mismatch_worklist is not None else None
        warmup = {original.resolve(): retry.resolve() for original, retry in args.warmup_retry}
        timed = {original.resolve(): retry.resolve() for original, retry in args.timed_retry}
        bands = [directory.resolve() for directory in args.band]
        if (len(warmup | timed) != len(args.warmup_retry) + len(args.timed_retry)
                or any(p.parent not in bands for p in warmup | timed)):
            raise ValueError("Select each original pair failure once and include its band")
        for directory in bands:
            for row in verify_band(directory, assets, cohort, cohort_sha, config, matrix_sha,
                                   worklist=worklist,
                                   warmup_retries=[(p, q) for p, q in warmup.items() if p.parent == directory],
                                   timed_retries=[(p, q) for p, q in timed.items() if p.parent == directory]):
                key = row["model"], row["context"], row["batch"]
                if key in received:
                    raise ValueError(f"Select one band per model/context/batch: {key}")
                received[key] = row
        rows = []
        for model in MODEL_KEYS:
            for context in CONTEXTS:
                planned = plan_band(assets, cohort, cohort_sha, model, context, CONCURRENCIES[-1], DEVICE_BYTES, Path("."))
                for cell in planned["cells"]:
                    key = model, context, cell["batch"]
                    row = received.get(key, dict(model=model, context=context, batch=cell["batch"],
                                                 status="missing" if cell["status"] == "planned" else cell["status"],
                                                 requests=cell["requests"]))
                    row = dict(runtime_kv_bytes=cell["runtime_kv_bytes"],
                               calibration_kv_bytes=cell["calibration_kv_bytes"]) | row
                    if row["status"] == "kv_capacity_precheck":
                        row.update(stage="capacity_precheck", failure_kind="kv_capacity_precheck",
                                   signal=f"{CAPACITY_PREFIX}: runtime KV {row['runtime_kv_bytes']} bytes, "
                                          f"calibration KV {row['calibration_kv_bytes']} bytes, "
                                          f"device capacity {DEVICE_BYTES} bytes (no CUDA allocation attempted)")
                    rows.append(row)
        write_json(args.output, dict(kind="packloop-gsm8k-a800-single-pass-audit", schema_version=1,
                                     baseline="shared_sglang_ar", scope=TIMING_SCOPES["backlogged"],
                                     cohort_sha256=cohort_sha, matrix_sha256=matrix_sha, cells=rows,
                                     a800_grid_summary=summarize_grid(rows)))
        if args.mismatch_worklist is not None:
            write_json(args.mismatch_worklist, dict(kind="packloop-gsm8k-a800-mismatch-worklist-v1", diagnostic_only=True,
                                                   cohort_sha256=cohort_sha, cells=worklist))
        if args.csv is not None:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"PackLoop band audit rejected an artifact: {error}\n")
    print(f"{sum(row['status'] == 'ok' for row in rows)}/{len(rows)} accepted")


if __name__ == "__main__":
    main()
