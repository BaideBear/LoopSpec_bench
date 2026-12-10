"""Verify completed single-pass A800 cells and export separate matrix coverage."""
import argparse
import csv
import re
from hashlib import sha256
from io import StringIO
from pathlib import Path
from subprocess import CalledProcessError

from bench.common import MODELS, decode_json_bytes, digest, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import timing_implementations
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE, OURO_DEPTH, planned_cells, sha256_file
from bench.recurrent.packloop_ragged import RAGGED_AUDIT, load_ragged_costs, ragged_cost_provenance
from scripts.audit_shared_a800 import (
    A800, _execution_source, _kv_regime, _model_environment, _profile, _verify_packloop_bindings,
    _verify_pipeline_identity,
)
from scripts.run_shared_a800_cell import (
    CAPACITY_PREFIX, context_bounds, frozen_calibration_context_cap, huginn_calibration_kv_bytes,
    query_gpu, query_gpu_capacity, stage_failure,
)


STAGE = "single-pass"
STAGES = ("calibration", "width", STAGE)
CELL = ("model", "draft", "workload", "batch")
REPORT_KIND = "shared-a800-single-pass-coverage-v2"
CSV_FIELDS = (*CELL, "method", "timed_cases", "matched_cases", "gpu_uuid", "commit",
              "batch_speedup", "decode_speedup", "ar_tokens_per_second", "method_tokens_per_second", "timing_sha256",
              "packloop_cost_approximation")
STATUS_FIELDS = (*CELL, "status", "stage", "failure_kind", "signal", "exit_code", "gpu_uuid", "receipt_sha256")


def _option(options, flag):
    if options.count(flag) != 1:
        raise ValueError(f"Expected one receipt argument {flag}")
    i = options.index(flag) + 1
    if i == len(options) or options[i].startswith("--"):
        raise ValueError(f"Missing receipt argument {flag}")
    return options[i]


def _read_receipt(directory):
    path = directory / "pipeline.json"
    receipt = path.read_bytes()
    state = decode_json_bytes(path, receipt)
    manifest = state["manifest"]
    stages = tuple(step[0] for step in manifest["steps"])
    done = tuple(entry["name"] for entry in state["completed"])
    if (stages[-1:] != (STAGE,) or stages != tuple(name for name in STAGES if name in stages)
            or manifest["steps"][-1][1] != "bench.recurrent.benchmark"
            or manifest["steps"][-1][2].count("--a800-paired64") != 1):
        raise ValueError(f"Receipt is not for the single-pass A800 protocol: {directory}")
    return state, manifest, stages, done, sha256(receipt).hexdigest()


def _load_seal(directory):
    state, manifest, stages, done, receipt_sha = _read_receipt(directory)
    hashes = {entry["name"]: entry["sha256"] for entry in state["completed"]}
    status = state["status"]
    if status == "ok" and state["stage"] is None and done == stages:
        pass
    elif status == "mismatch" and state["stage"] == STAGE and done == stages[:-1]:
        hashes[STAGE] = state["artifact_sha256"]
    else:
        raise ValueError(f"Receipt does not seal a completed timing stage: {directory}")
    timing = None
    for name, checksum in hashes.items():
        artifact = directory / (f"{name}.json.gz" if name == STAGE else f"{name}.json")
        raw = artifact.read_bytes()
        if sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Receipt digest differs from {artifact.name}")
        if name == STAGE:
            timing = decode_json_bytes(artifact, raw)
    if timing["status"] != status:
        raise ValueError("Timing and pipeline disagree on terminal status")
    return timing, manifest, hashes, receipt_sha


def verify_failure(config, directory, *, matrix_sha, profile, legacy_signal=None):
    state, manifest, stages, done, receipt_sha = _read_receipt(directory)
    options = manifest["steps"][-1][2]
    fingerprints = {"--native-packloop-attention", "--unified-decode-attention"} & set(options)
    expected_flags = {"native-packloop": {"--native-packloop-attention"},
                      "unified-decode": {"--unified-decode-attention"}, "default": set()}
    stage, rc = state["stage"], state["exit_code"]
    model, draft, panel, batch = (_option(options, f"--{k}") for k in CELL)
    key = (model, int(draft), panel, int(batch))
    if (state["status"] != "failed" or stage not in stages or done != stages[:stages.index(stage)]
            or type(rc) is not int or manifest["matrix_sha256"] != matrix_sha
            or fingerprints != expected_flags[profile]
            or not any(key == tuple(row[k] for k in CELL) for row in planned_cells(config))):
        raise ValueError(f"Receipt does not identify a failed single-pass cell: {directory}")
    for row in state["completed"]:
        if sha256_file(directory / f"{row['name']}.json") != row["sha256"]:
            raise ValueError(f"Completed stage changed in failed cell: {directory}")
    failure = state.get("failure", {"kind": "stage_error"})
    if legacy_signal is not None:
        if (failure["kind"] != "stage_error" or stage != "calibration" or rc <= 0
                or legacy_signal["receipt_sha256"] != receipt_sha or legacy_signal["stage"] != stage
                or legacy_signal["failure"]["kind"] not in ("cuda_oom", "kv_capacity_rejected")):
            raise ValueError(f"Archived memory evidence does not match the failed calibration: {directory}")
        failure = legacy_signal["failure"]
    kind = failure["kind"]
    if kind in ("cuda_oom", "kv_capacity_rejected"):
        log = directory / f"{stage}.log"
        offset = failure["log_offset"]
        if (rc <= 0 or type(offset) is not int or not 0 <= offset < log.stat().st_size
                or failure != stage_failure(log, offset, rc)):
            raise ValueError(f"Memory failure evidence changed: {directory}")
    elif kind == "process_signal":
        if rc >= 0 or failure != stage_failure(directory / f"{stage}.log", 0, rc):
            raise ValueError(f"Signal failure must come from the child exit status: {directory}")
    elif kind != "stage_error":
        raise ValueError(f"Unknown stage failure kind: {kind}")
    return dict(zip(CELL, key, strict=True), status=kind if kind != "stage_error" else "failed",
                stage=stage, exit_code=rc, failure_kind=kind, signal=failure.get("signal"),
                gpu_uuid=manifest["gpu_uuid"], commit=manifest["git_commit"], receipt_sha256=receipt_sha,
                path=str(directory), **({"archived_calibration_failure": failure} if legacy_signal else {}))


def verify_plan_binding(manifest, plan):
    options = manifest["steps"][-1][2]
    if plan is None:
        if "--mixed64-plan" in options:
            raise ValueError("Audit mixed-batch and previous fixed-tier receipts separately")
        return
    original = _option(options, "--mixed64-plan")
    index = options.index("--mixed64-plan")
    if not Path(original).is_absolute() or options[index + 2:index + 3] != [plan[1]] or (
        manifest["inputs"].get(original) != plan[1]
    ):
        raise ValueError("Pipeline receipt does not bind the supplied mixed-batch plan")


def _retry_options(options, *, calibration_path=False):
    options = list(options)
    flags = ("--sglang-memory-fraction", "--packloop-calibration") if calibration_path else (
        "--sglang-memory-fraction",
    )
    for flag in flags:
        if flag in options:
            _option(options, flag)
            index = options.index(flag)
            del options[index:index + 2]
    return options


def verify_calibration_retry(config, original, retry, *, matrix_sha, profile, plan, legacy_signal=None):
    """Accept a retry relationship only when the original never began timing."""
    prior = verify_failure(config, original, matrix_sha=matrix_sha, profile=profile, legacy_signal=legacy_signal)
    _, old, old_stages, _, original_sha = _read_receipt(original)
    state, new, new_stages, _, retry_sha = _read_receipt(retry)
    for manifest in (old, new):
        verify_plan_binding(manifest, plan)
    if (original.resolve() == retry.resolve() or prior["stage"] != "calibration"
            or prior["receipt_sha256"] != original_sha
            or (original / f"{STAGE}.log").exists() or (original / f"{STAGE}.json.gz").exists()
            or old_stages != ("calibration", STAGE) or new_stages != old_stages
            or state["status"] not in ("ok", "mismatch", "failed")):
        raise ValueError("A calibration retry requires a terminal pair with no original timed stage")
    identity = ("gpu_uuid", "matrix_sha256", "inputs", "upstream")
    if any(old.get(key) != new.get(key) for key in identity):
        raise ValueError("Calibration retry changed the GPU, input artifacts, or upstream pins")
    for (name, old_module, before), (_, new_module, after) in zip(old["steps"], new["steps"], strict=True):
        timing = name == STAGE
        if (old_module != new_module or _retry_options(before, calibration_path=timing)
                != _retry_options(after, calibration_path=timing)):
            raise ValueError(f"Calibration retry changed {name} arguments beyond the KV budget and artifact path")
        if timing and any(Path(_option(options, "--packloop-calibration")) != directory.resolve() / "calibration.json"
                          for options, directory in ((before, original), (after, retry))):
            raise ValueError("Calibration retry must use each attempt's own calibration")
    return prior, state["status"], retry_sha


def verify_draft_cli_retry(config, original, retry, *, matrix_sha, profile, plan):
    """Prove that the original Huginn worker stopped at argument parsing."""
    prior = verify_failure(config, original, matrix_sha=matrix_sha, profile=profile)
    failed, old, _, _, original_sha = _read_receipt(original)
    state, new, stages, _, retry_sha = _read_receipt(retry)
    for manifest in (old, new):
        verify_plan_binding(manifest, plan)
    if (original.resolve() == retry.resolve() or prior["receipt_sha256"] != original_sha
            or (prior["model"], prior["draft"], prior["stage"], prior["exit_code"], prior["failure_kind"])
            != ("huginn-3.5b", 4, STAGE, 2, "stage_error")
            or (original / f"{STAGE}.json.gz").exists() or stages != (STAGE,)
            or state["status"] not in ("ok", "mismatch", "failed")):
        raise ValueError("A draft CLI retry requires a terminal Huginn depth-4 parse failure without timings")
    raw = (original / f"{STAGE}.log").read_bytes()
    errors = [line for line in raw.decode(errors="replace").splitlines() if line.startswith("benchmark.py: error:")]
    expected = "benchmark.py: error: argument --draft: invalid choice: 4 (choose from 1, 2, 8, 16)"
    if errors != [expected]:
        raise ValueError("Original worker log does not establish the Huginn depth-4 parse failure")
    identity = ("gpu_uuid", "matrix_sha256", "upstream")
    if (any(old.get(key) != new.get(key) for key in identity) or old["git_commit"] == new["git_commit"]
            or old["steps"][-1] != new["steps"][0]):
        raise ValueError("Draft CLI retry changed GPU, upstream, or worker arguments")
    inputs = dict(old["inputs"])
    for row in failed["completed"]:
        name = row["name"]
        flag = {"calibration": "--packloop-calibration", "width": "--packloop-width-sweep"}[name]
        path = original.resolve() / f"{name}.json"
        if _option(old["steps"][-1][2], flag) != str(path):
            raise ValueError("Original worker did not use its sealed tuning artifact")
        inputs[str(path)] = row["sha256"]
    if new["inputs"] != inputs or any(sha256_file(Path(path)) != checksum for path, checksum in inputs.items()):
        raise ValueError("Draft CLI retry changed the frozen inputs or sealed tuning")
    prior.update(status="draft_cli_rejected", failure_kind="draft_cli_rejected", signal=expected,
                 log_sha256=sha256(raw).hexdigest())
    return prior, state["status"], retry_sha


def verify_runtime_admission_retry(config, original, retry, *, matrix_sha, profile, plan):
    """Bind a compact Huginn allocator rejection to a same-GPU timing attempt."""
    prior = verify_failure(config, original, matrix_sha=matrix_sha, profile=profile)
    _, old, old_stages, _, original_sha = _read_receipt(original)
    state, new, new_stages, _, retry_sha = _read_receipt(retry)
    for manifest in (old, new):
        verify_plan_binding(manifest, plan)
    before, after = old["steps"][-1][2], new["steps"][-1][2]
    if (original.resolve() == retry.resolve() or prior["receipt_sha256"] != original_sha
            or (prior["model"], prior["stage"], prior["failure_kind"]) != ("huginn-3.5b", STAGE, "kv_capacity_rejected")
            or "--huginn-compact-kv" not in before or (original / f"{STAGE}.json.gz").exists()
            or old_stages != (STAGE,) or new_stages != old_stages
            or state["status"] not in ("ok", "mismatch", "failed")):
        raise ValueError("A runtime admission retry requires a terminal compact Huginn KV rejection without timings")
    log = original / f"{STAGE}.log"
    trace = log.read_text(errors="replace")
    geometry = re.search(r"Compact Huginn KV pool needs (\d+) bytes, have (\d+) profiled bytes", prior["signal"])
    if (not geometry or int(geometry[1]) <= int(geometry[2])
            or any(f"in {frame}" not in trace for frame in (
                "load_sglang_huginn", "_resolve_memory_pool_config", "check_kv_budget",
            ))):
        raise ValueError("Original log does not establish a rejection while profiling the startup KV pool")
    if ({k: v for k, v in old.items() if k != "steps"} != {k: v for k, v in new.items() if k != "steps"}
            or any(sha256_file(Path(path)) != checksum for path, checksum in old["inputs"].items())):
        raise ValueError("Runtime admission retry changed GPU, execution code, or sealed inputs")
    previous = float(_option(before, "--sglang-memory-fraction")) if "--sglang-memory-fraction" in before else 0.
    raised = float(_option(after, "--sglang-memory-fraction"))
    if not 0 <= previous < raised < 1 or _retry_options(before) != _retry_options(after):
        raise ValueError("Runtime admission retry must only raise the SGLang memory fraction")
    return dict(prior, log_sha256=sha256_file(log)), state["status"], retry_sha


def verify_cell(config, assets, cohort, directory, *, matrix_sha, profile, worklist=None, plan=None):
    timing, manifest, hashes, receipt_sha = _load_seal(directory)
    setup = timing["setup"]
    model, draft, workload, batch = (setup[key] for key in CELL)
    if (type(draft) is not int or type(batch) is not int
            or model not in config["models"] or draft not in config["models"][model]["draft_depths"]
            or workload not in ("historical", "independent") or batch not in config["batch_sizes"]):
        raise ValueError("Timing is outside the planned A800 matrix")
    input_cohort = cohort if workload == "independent" else None
    records, cases = paired64.load_cases(config, assets, input_cohort, model, workload, batch)
    verify_plan_binding(manifest, plan)
    slots = paired64.frozen_slots(plan, config, model, workload, batch, records, cases)
    implementations = timing_implementations(config["speculative_methods"])
    methods = list(implementations)
    target = HUGINN_DEPTH if model == "huginn-3.5b" else OURO_DEPTH
    model_manifest = read_json(assets / "models" / MODELS[model] / "benchmark_manifest.json")
    expected = dict(
        mode="single_pass", methods=methods, method_implementations=implementations, matrix_sha256=matrix_sha,
        comparison=config["comparison"], canonical=config["canonical"], tokens=config["tokens"],
        cases_sha256=digest(cases), case_count=len(cases), timing_slots_sha256=digest(slots),
        timed_cases=len(slots), max_timed_cases=paired64.MAX_CASES, seed=paired64.SEED, context=paired64.CONTEXT,
        target_depth=target, initial_state=HUGINN_INITIAL_STATE if target == HUGINN_DEPTH else None,
        backend="shared_eager_sglang_model_runner", reference_role="same_gpu_sglang_ar",
        correctness_scope="timed_slots", warmup_tokens_per_arm=4, audit_target_logits=False,
        gpu=A800, dtype=config["models"][model]["dtype"], model_manifest_sha256=model_manifest["manifest_sha256"],
    )
    if input_cohort is not None:
        expected["cohort_sha256"] = config["independent_cohort_sha256"]
    else:
        expected["cohort_sha256"] = None
    expected["mixed64_plan_sha256"] = plan[1] if plan is not None else None
    if ((timing["kind"], timing["schema_version"]) != (paired64.PROTOCOL, 2)
            or model_manifest["weights_verified"] is not True or _profile(setup) != profile
            or not all(setup.get(k) == v for k, v in expected.items())
            or {"reference_sha256", "reference_job_sha256", "historical_references", "sampling"} & setup.keys()):
        raise ValueError("Timing setup differs from the frozen single-pass protocol")
    _verify_pipeline_identity(manifest, setup, "Single-pass pipeline")
    if setup["cuda_visible_devices"] != manifest["gpu_uuid"]:
        raise ValueError("Timing did not use the receipt's pinned physical GPU")
    options = manifest["steps"][-1][2]
    original_assets = Path(_option(options, "--a800-assets"))
    inputs = manifest["inputs"]
    if (not original_assets.is_absolute()
            or tuple(_option(options, f"--{key}") for key in CELL) != (model, str(draft), workload, str(batch))
            or inputs.get(str(original_assets / config["canonical"]["path"])) != config["canonical"]["sha256"]
            or "--reference" in options or "--verified-correctness" in options):
        raise ValueError("Timing setup or frozen input digest differs from the receipt")
    if workload == "independent":
        original_cohort = _option(options, "--paired64-cohort")
        if (not Path(original_cohort).is_absolute()
                or inputs.get(original_cohort) != config["independent_cohort_sha256"]):
            raise ValueError("Expanded input digest differs from the receipt")
    elif "--paired64-cohort" in options:
        raise ValueError("Historical timing cannot use the expanded input panel")
    _verify_packloop_bindings(manifest, hashes, setup, STAGE)
    arena = _kv_regime(setup)
    packloop = setup.get("packloop_adaptive", {})
    approximation = packloop.get("cost_approximation")
    allow_approximation = "--approximate-packloop-costs" in options
    if packloop.get("calibration_schema") == RAGGED_AUDIT or packloop.get("attention_costs") == "per_layout_ragged":
        identity = packloop["calibration_identity"]
        if (plan is None or profile != "native-packloop" or target != HUGINN_DEPTH
                or arena["layout"] != "huginn_role_compact" or identity.get("gpu_uuid") != setup["gpu_uuid"]
                or packloop["calibration_schema"] != RAGGED_AUDIT or packloop["attention_costs"] != "per_layout_ragged"
                or not packloop.get("width_sweep_sha256")):
            raise ValueError("Ragged calibration timing used a different benchmark or runtime")
        calibration = Path(_option(options, "--packloop-calibration"))
        raw = calibration.read_bytes()
        if sha256(raw).hexdigest() != packloop["calibration_sha256"]:
            raise ValueError("Ragged calibration changed after timing")
        artifact = decode_json_bytes(calibration, raw)
        load_ragged_costs(artifact, identity=identity, draft=draft, workload=workload,
                          slots=slots, records=records, tokens=config["tokens"], plan_sha=plan[1],
                          shared_prompt_kv=arena["shared_prompt_kv"], allow_approximation=allow_approximation)
        if approximation != ragged_cost_provenance(artifact, identity):
            raise ValueError("Ragged calibration provenance differs from the sealed timing")
    elif approximation is not None or allow_approximation:
        raise ValueError("Approximate PackLoop timing requires the ragged Huginn cost table")
    execution_source = _execution_source(setup)
    witness_schema = setup.get("mismatch_witness_schema")
    if witness_schema not in (None, paired64.WITNESS_SCHEMA):
        raise ValueError("Unknown single-pass mismatch witness schema")
    summary = paired64.summarize(timing["cases"], slots, records, config["tokens"], methods,
                                 share_prompt_kv=arena["shared_prompt_kv"], require_witnesses=witness_schema is not None)
    accepted = sum(row["matched_cases"] == len(slots) for row in summary["methods"].values())
    terminal = "ok" if accepted == len(methods) else "mismatch"
    if timing["status"] != terminal or digest(timing["summary"]) != digest(summary):
        raise ValueError("Recomputed timings or correctness differ from the sealed summary")
    curve_environment = digest(dict(
        gpu=manifest["gpu_uuid"], model=_model_environment(setup), profile=profile, arena=arena,
        memory_fraction=setup["arena"].get("sglang_memory_fraction"), packloop=setup["packloop_adaptive"],
    ))
    if worklist is not None and terminal == "mismatch":
        divergent = []
        for row in timing["cases"]:
            differences = row["first_shared_ar_difference"]
            if not any(i is not None for lanes in differences.values() for i in lanes):
                continue
            divergent.append(dict(
                slot=row["slot"], samples=row["samples"], order=row["order"], first_shared_ar_difference=differences,
                input_sha256=[r["input_sha256"] for r in row["arms"]["ar"]["requests"]],
                witnesses=row.get("mismatch_witnesses"),
            ))
        worklist.append(dict(
            **{key: setup[key] for key in CELL}, gpu_uuid=manifest["gpu_uuid"],
            path=str(directory), timing_sha256=hashes[STAGE], receipt_sha256=receipt_sha, slots=divergent,
        ))
    return dict(
        **{key: setup[key] for key in CELL}, status="accepted" if terminal == "ok" else "mismatch",
        accepted_methods=accepted, timing_sha256=hashes[STAGE], receipt_sha256=receipt_sha, path=str(directory),
        gpu_uuid=manifest["gpu_uuid"], commit=setup["git_commit"], execution_source=execution_source,
        execution_environment=curve_environment, runtime=setup["runtime"], arena=arena, summary=summary,
        **({"packloop_cost_approximation": approximation} if approximation is not None else {}),
    )


def compact_huginn_calibration_prechecks(config, assets, cohort, cells, gpu):
    """Check only pending homogeneous Huginn calibrations with a saved width sweep."""
    model = "huginn-3.5b"
    cells = [cell for cell in cells if cell["model"] == model and cell["status"] == "missing"]
    if not cells:
        return
    uuid, _, _ = query_gpu(gpu)
    capacity = query_gpu_capacity(uuid)
    shape = read_json(assets / "models" / MODELS[model] / "config.json")
    bounds = {}
    for cell in cells:
        panel, batch = cell["workload"], cell["batch"]
        if panel not in bounds:
            records, _ = paired64.load_cases(config, assets, cohort if panel == "independent" else None,
                                             model, panel, batch)
            bounds[panel] = frozen_calibration_context_cap(context_bounds(records, config["tokens"]), None)
        context = bounds[panel]
        required = huginn_calibration_kv_bytes(batch, context, compact=True, shape=shape)
        if required >= capacity:
            cell.update(status="kv_capacity_precheck", stage="calibration", failure_kind="kv_capacity_precheck",
                        gpu_uuid=uuid, calibration_context=context, calibration_kv_bytes=required,
                        gpu_capacity_bytes=capacity, inference_measured=False,
                        signal=f"{CAPACITY_PREFIX}: homogeneous compact Huginn B={batch}, context={context} "
                               f"needs {required / 2**30:.2f} GiB of KV on a {capacity / 2**30:.2f} GiB GPU; "
                               "no CUDA allocation attempted")


def coverage(config, assets, cohort, directories, *, matrix_sha, profile, failed_directories=(), worklist=None,
             compact_huginn_calibration_gpu=None, plan=None, calibration_retries=(), draft_cli_retries=(),
             runtime_admission_retries=(), legacy_signals=()):
    if plan is not None and sha256_file(Path(plan[0])) != plan[1]:
        raise ValueError("Mixed-batch timing plan checksum differs")
    directories, failed_directories = list(directories), list(failed_directories)
    archived = {}
    for entry in legacy_signals:
        path = Path(entry["path"]).resolve()
        if path in archived:
            raise ValueError(f"Select one archived calibration signal for {path}")
        archived[path] = entry
    retry_history = {}
    for pairs, verify, field in (
        (calibration_retries, verify_calibration_retry, "original_calibration_failure"),
        (draft_cli_retries, verify_draft_cli_retry, "original_draft_cli_failure"),
        (runtime_admission_retries, verify_runtime_admission_retry, "original_runtime_admission_failure"),
    ):
        for original, retry in pairs:
            options = {"legacy_signal": archived.pop(original.resolve(), None)} if verify is verify_calibration_retry else {}
            prior, status, checksum = verify(config, original, retry, matrix_sha=matrix_sha, profile=profile,
                                             plan=plan, **options)
            key = tuple(prior[k] for k in CELL)
            history, previous, _, previous_sha = retry_history.get(key, ({}, None, None, None))
            if (field in history or previous is not None and (
                previous.resolve() != original.resolve() or previous_sha != prior["receipt_sha256"]
            )):
                raise ValueError(f"Select one connected sequence of retry receipts for {key}")
            retry_history[key] = (history | {field: prior}, retry, status, checksum)
    for _, retry, status, _ in retry_history.values():
        (failed_directories if status == "failed" else directories).append(retry)
    measured = {}
    for directory in directories:
        options = {} if plan is None else {"plan": plan}
        cell = verify_cell(config, assets, cohort, directory, matrix_sha=matrix_sha, profile=profile,
                           worklist=worklist, **options)
        key = tuple(cell[k] for k in CELL)
        if key in measured:
            raise ValueError(f"Select exactly one sealed receipt for {key}")
        measured[key] = cell
    failures = {}
    for directory in failed_directories:
        verify_plan_binding(_read_receipt(directory)[1], plan)
        cell = verify_failure(config, directory, matrix_sha=matrix_sha, profile=profile,
                              legacy_signal=archived.pop(directory.resolve(), None))
        key = tuple(cell[k] for k in CELL)
        if key in failures or key in measured:
            raise ValueError(f"Select exactly one outcome for {key}")
        failures[key] = cell
    if archived:
        raise ValueError("Archived calibration signals must match selected failure or retry receipts")
    outcomes = measured | failures
    for key, (history, _, _, checksum) in retry_history.items():
        if outcomes.get(key, {}).get("receipt_sha256") != checksum:
            raise ValueError(f"Retry outcome differs from the verified pair for {key}")
        outcomes[key].update(history)
    rows = [outcomes.get(tuple(cell[k] for k in CELL), dict(
        **{key: cell[key] for key in CELL}, status="missing",
    )) for cell in planned_cells(config)]
    if compact_huginn_calibration_gpu is not None:
        if cohort is None:
            raise ValueError("Pass the frozen --cohort for compact Huginn calibration prechecks")
        compact_huginn_calibration_prechecks(config, assets, cohort, rows, compact_huginn_calibration_gpu)
    accepted = sum(cell["status"] == "accepted" for cell in rows)
    return dict(kind=REPORT_KIND, schema_version=2, matrix_sha256=matrix_sha, profile=profile,
                status="ok" if accepted == len(rows) else "incomplete", expected_cells=len(rows),
                sealed_cells=len(measured), accepted_cells=accepted,
                accepted_method_cells=sum(cell["accepted_methods"] for cell in measured.values()), cells=rows,
                **({"mixed64_plan_sha256": plan[1]} if plan is not None else {}))


def performance_csv(report):
    stream = StringIO()
    table = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    table.writeheader()
    for cell in report["cells"]:
        if cell["status"] not in ("accepted", "mismatch"):
            continue
        summary = cell["summary"]
        for method, row in summary["methods"].items():
            speedup = row["speedup"]
            if speedup is None:
                continue
            table.writerow(dict(
                **{k: cell[k] for k in (*CELL, "gpu_uuid", "commit", "timing_sha256")},
                method=method, timed_cases=summary["timed_cases"], matched_cases=row["matched_cases"],
                batch_speedup=speedup["tokens_per_second"], decode_speedup=speedup["decode_tokens_per_second"],
                ar_tokens_per_second=summary["shared_ar"]["tokens_per_second"],
                method_tokens_per_second=row["timing"]["tokens_per_second"],
                packloop_cost_approximation=(
                    cell.get("packloop_cost_approximation") if method.startswith("packloop") else None
                ),
            ))
    return stream.getvalue()


def status_csv(report):
    stream = StringIO()
    table = csv.DictWriter(stream, fieldnames=STATUS_FIELDS, lineterminator="\n")
    table.writeheader()
    table.writerows({key: cell.get(key) for key in STATUS_FIELDS} for cell in report["cells"])
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, help="Frozen expanded input panel for independent cells")
    parser.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--pipeline", type=Path, action="append", default=[], metavar="DIRECTORY")
    parser.add_argument("--failed-pipeline", type=Path, action="append", default=[], metavar="DIRECTORY")
    parser.add_argument("--calibration-retry", type=Path, action="append", nargs=2, default=[],
                        metavar=("ORIGINAL", "RETRY"), help="Retain a failed calibration with its terminal retry")
    parser.add_argument("--draft-cli-retry", type=Path, action="append", nargs=2, default=[],
                        metavar=("ORIGINAL", "RETRY"), help="Retain a Huginn depth-4 parse failure with its terminal retry")
    parser.add_argument("--runtime-admission-retry", type=Path, action="append", nargs=2, default=[],
                        metavar=("ORIGINAL", "RETRY"), help="Retain a compact Huginn KV rejection before timing")
    parser.add_argument("--archived-calibration-signals", type=Path, action="append", default=[],
                        help="Verify explicit memory signals against old failure receipts and original log digests")
    parser.add_argument("--compact-huginn-calibration-gpu", type=int, choices=(4, 5, 6, 7),
                        help="Precheck missing compact Huginn cells that need homogeneous calibration "
                             "with a saved width sweep")
    parser.add_argument("--profile", choices=("native-packloop", "unified-decode", "default"), default="native-packloop")
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--performance-csv", type=project_path)
    parser.add_argument("--status-csv", type=project_path)
    parser.add_argument("--mismatch-worklist", type=project_path, help="Export audited same-input divergences for replay")
    args = parser.parse_args()
    paths = [p for p in (args.output, args.performance_csv, args.status_csv, args.mismatch_worklist) if p is not None]
    if any(p.exists() for p in paths) or len(set(paths)) != len(paths):
        parser.error("Choose new and distinct result paths")
    try:
        worklist = [] if args.mismatch_worklist is not None else None
        legacy_signals = [entry for path in args.archived_calibration_signals for entry in read_json(path)]
        report = coverage(read_json(CONFIG), args.assets, args.cohort, args.pipeline,
                          matrix_sha=sha256_file(CONFIG), profile=args.profile, failed_directories=args.failed_pipeline,
                          worklist=worklist, compact_huginn_calibration_gpu=args.compact_huginn_calibration_gpu,
                          plan=args.mixed64_plan, calibration_retries=args.calibration_retry,
                          draft_cli_retries=args.draft_cli_retry, runtime_admission_retries=args.runtime_admission_retry,
                          legacy_signals=legacy_signals)
    except (CalledProcessError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    write_json(args.output, report)
    if args.mismatch_worklist is not None:
        write_json(args.mismatch_worklist, dict(kind="shared-a800-mismatch-worklist-v1", diagnostic_only=True,
                                                matrix_sha256=report["matrix_sha256"], profile=args.profile,
                                                cells=worklist))
    for path, render in ((args.performance_csv, performance_csv), (args.status_csv, status_csv)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="") as output:
                output.write(render(report))
    print(f"{report['status']}: {report['accepted_cells']}/{report['expected_cells']} accepted, "
          f"{report['sealed_cells']} sealed, {report['accepted_method_cells']} accepted method-cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
