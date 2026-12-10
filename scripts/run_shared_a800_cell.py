"""Run one frozen A800 cell on a caller-pinned, idle physical GPU."""
import argparse
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
from signal import Signals
import socket
import subprocess
import sys
from time import monotonic, sleep

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, ROOT, UPSTREAM, decode_json_bytes, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.acceptance import KIND, SCHEMA_VERSION
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.benchmark import arena_geometry, correctness_methods, method_prefills
from bench.recurrent.matrix import (
    CONFIG, EXPANDED_REFERENCE_PROTOCOL, HUGINN_DEPTH, HUGINN_INITIAL_STATE, OURO_DEPTH, historical_records,
    independent_batches, load_reference, sha256_file, verify_expanded_inputs, verify_reference_job,
)
from bench.recurrent.sglang_compact_kv import layer_kv_bytes
from scripts.a800_failure import EXCEPTION_LINE, memory_failure
from scripts.audit_shared_a800 import A800, PREFLIGHT, _execution_source, _profile, _verified_checks


PROFILES = {"default": (), "native-packloop": ("--native-packloop-attention",),
            "unified-decode": ("--unified-decode-attention",)}
BENCHMARK = "bench.recurrent.benchmark"
CALIBRATE = "bench.recurrent.packloop_calibrate"
WIDTH = "bench.recurrent.packloop_width"
SUMMARY = "bench.recurrent.a800_summary"
GPU_LOCK_ROOT = Path(os.environ.get("LOOPSPEC_GPU_LOCK_ROOT", "/gx"))
GPU_ADMISSION_POLL_SECONDS = 2
CALIBRATION_CONTEXTS = (8, 64, 256, 576, 1024, 1056)
CALIBRATION_WIDTHS = (3, 8)
CALIBRATION_BLOCK = 8
CAPACITY_PREFIX = "KV_CAPACITY_PRECHECK"


def stage_failure(log, offset, rc):
    evidence = dict(kind="stage_error")
    if rc < 0:
        try:
            evidence.update(kind="process_signal", signal=Signals(-rc).name)
        except ValueError:
            evidence.update(kind="process_signal", signal=str(-rc))
        return evidence
    if rc == 0 or not log.is_file():
        return evidence
    with log.open("rb") as stream:
        stream.seek(max(offset, log.stat().st_size - 65536))
        lines = stream.read().decode(errors="replace").splitlines()
    line = next((line for line in reversed(lines) if EXCEPTION_LINE.match(line)), "")
    if failure := memory_failure(line):
        return dict(failure, log=log.name, log_offset=offset, log_sha256=sha256_file(log))
    return evidence


def stage_output(directory, stage):
    return directory / (f"{stage}.json.gz" if stage in ("timing", "drift-timing", "single-pass") else f"{stage}.json")


def context_bounds(records, tokens):
    lengths = [len(prompt) for prompt, _ in records.values()]
    return min(lengths), max(lengths) + tokens - 1


def verify_calibration_context_cap(cap, bounds):
    if bounds[0] < CALIBRATION_CONTEXTS[0] or bounds[1] > cap:
        raise ValueError(f"Calibration context cap {cap} does not cover frozen positions {bounds[0]}..{bounds[1]}")


def uses_frozen_calibration_bound(args):
    return not args.preflight_only and args.calibration is None and args.width_sweep is not None


def frozen_calibration_context_cap(bounds, requested):
    cap = requested if requested is not None else min(
        CALIBRATION_CONTEXTS[-1], max(CALIBRATION_CONTEXTS[0] + 1, bounds[1]),
    )
    verify_calibration_context_cap(cap, bounds)
    return cap


def calibration_grid(args, config):
    cap = getattr(args, "calibration_context_cap", None)
    last_batch = max(config["batch_sizes"]) if args.width_sweep is None else args.batch
    batches = tuple(b for b in config["batch_sizes"] if b <= last_batch)
    contexts = CALIBRATION_CONTEXTS if cap is None else tuple(n for n in CALIBRATION_CONTEXTS if n < cap) + (cap,)
    return batches, contexts


def huginn_calibration_kv_bytes(batch, max_context, *, compact, shape):
    """Compute the homogeneous attention probe's BF16 KV lower bound, excluding weights and workspace."""
    pre, recurrent, post, heads, dim = (shape[k] for k in (
        "n_layers_in_prelude", "n_layers_in_recurrent_block", "n_layers_in_coda", "num_key_value_heads", "head_dim",
    ))
    if (pre, recurrent, post, heads, dim) != (2, 4, 2, 55, 96):
        raise ValueError("Unexpected physical Huginn attention geometry for calibration")
    capacity = batch * (max_context + max(*CALIBRATION_WIDTHS, CALIBRATION_BLOCK))
    full = capacity * HUGINN_DEPTH
    layer_slots = ((capacity,) * pre + (full,) * recurrent + (capacity,) * post
                   if compact else (full,) * (pre + recurrent + post))
    return layer_kv_bytes(layer_slots, heads=heads, key_dim=dim, value_dim=dim, element_bytes=2)


def verify_generated_huginn_calibration_budget(args, config, gpu_uuid):
    batches, contexts = calibration_grid(args, config)
    shape = read_json(args.assets / "models" / MODELS[args.model] / "config.json")
    required = huginn_calibration_kv_bytes(batches[-1], contexts[-1], compact=args.huginn_compact_kv, shape=shape)
    capacity = query_gpu_capacity(gpu_uuid)
    if required >= capacity:
        gib = 1024 ** 3
        raise ValueError(f"{CAPACITY_PREFIX}: generated Huginn PackLoop calibration "
                         f"(B={batches[-1]}, context={contexts[-1]}) "
                         f"needs {required / gib:.2f} GiB of KV alone on {capacity / gib:.2f} GiB GPU {gpu_uuid}. "
                         "This precheck does not test inference capacity. Provide same-GPU qualified calibration "
                         "covering this workload or use --preflight-only for the AR check.")


def verify_independent_reference(args, config, *, include_bounds=False):
    """Reject incomplete or incompatible HF references before acquiring a GPU."""
    model, path = args.model, args.reference
    sources = (path, path.with_suffix(".job.json"))
    hashes = {str(p): sha256_file(p) for p in sources}
    manifest = read_json(args.assets / "models" / MODELS[model] / "benchmark_manifest.json")
    if not manifest["weights_verified"]:
        raise ValueError(f"Unverified model weights: {model}")
    checkpoint = manifest["manifest_sha256"]
    historical, (context, seed) = historical_records(config, args.assets, model, checkpoint)
    job = verify_reference_job(path, model, config["models"][model]["dtype"], config["tokens"],
                               job_sha=hashes[str(sources[1])])
    if (job.get("reference_protocol"), job["max_context_tokens"], job["seed"], job.get("datasets"),
            job.get("samples_per_dataset"), job.get("expected_samples_sha256"),
            job.get("expected_model_manifest_sha256")) != (
        EXPANDED_REFERENCE_PROTOCOL, context, seed, config["datasets"], config["independent_samples_per_dataset"],
        config["independent_cohort_sha256"], checkpoint,
    ):
        raise ValueError("Expanded HF reference job differs from the frozen A800 cohort or checkpoint")
    records = load_reference(path, model, checkpoint, config["tokens"], job_id=job["id"],
                             initial_state=HUGINN_INITIAL_STATE if model == "huginn-3.5b" else None)
    verify_expanded_inputs(config, job, records, model)
    independent_batches(records, historical, config["datasets"], config["independent_samples_per_dataset"], args.batch)
    for sample, (_, expected) in historical.items():
        actual = records[sample][1]
        if actual != expected:
            index = next(i for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b)
            raise ValueError(f"Expanded HF output differs from historical HF for {sample} at token index {index}")
    if hashes != {str(p): sha256_file(p) for p in sources}:
        raise ValueError("Expanded HF reference changed during verification")
    if include_bounds:
        return hashes, context_bounds(records, config["tokens"])
    return hashes


def verify_packloop_inputs(args, config, gpu_uuid, bounds, *, frozen=None):
    """Check supplied calibration inputs before allocating the CUDA model."""
    from bench.recurrent.packloop_calibration import layout_costs
    from bench.recurrent.packloop_ragged import RAGGED_AUDIT, load_ragged_costs
    from bench.recurrent.packloop_width import BUDGET, CONTEXTS, verify_width_artifact

    hashes = {}

    def load(path):
        raw = path.read_bytes()
        hashes[str(path)] = sha256(raw).hexdigest()
        return decode_json_bytes(path, raw)

    def check_device(identity, *, borrowed=False):
        if ((not borrowed and identity["gpu_uuid"] != gpu_uuid.removeprefix("GPU-"))
                or identity.get("gpu") != A800
                or bool(identity.get("native_packloop_sha256")) != (args.profile == "native-packloop")
                or bool(identity.get("unified_decode_sha256")) != (args.profile == "unified-decode")):
            raise ValueError("PackLoop input belongs to a different GPU or attention profile")

    identity = None
    approximate = getattr(args, "approximate_packloop_costs", False)
    if args.calibration is not None:
        calibration = load(args.calibration)
        ragged = calibration.get("kind") == RAGGED_AUDIT
        if not ragged and (approximate or calibration.get("input") != "synthetic_kv_and_queries"
                           or calibration.get("diagnostic_only", False) is not False):
            raise ValueError("Formal A800 cells require a measured calibration table from packloop_calibrate; "
                             "diagnostic bank-control measurements are not eligible")
        identity = calibration["identity"]
        spec = config["models"][args.model]
        depth = HUGINN_DEPTH if args.model == "huginn-3.5b" else OURO_DEPTH
        manifest = read_json(args.assets / "models" / MODELS[args.model] / "benchmark_manifest.json")
        check_device(identity, borrowed=approximate)
        expected = dict(model=args.model, model_manifest_sha256=manifest["manifest_sha256"],
                        dtype=f"torch.{spec['dtype']}", deterministic=spec["deterministic"] or args.profile != "default")
        layout = "huginn_role_compact" if args.huginn_compact_kv else "rectangular"
        if (manifest["weights_verified"] is not True or any(identity[k] != v for k, v in expected.items())
                or identity.get("kv_layout", "rectangular") != layout):
            raise ValueError("PackLoop calibration belongs to a different checkpoint, precision, or KV layout")
        if ragged:
            if frozen is None or args.width_sweep is None:
                raise ValueError("Ragged calibration requires mixed64 inputs and an existing same-card width sweep")
            slots, records = frozen
            runtime_identity = identity | {"gpu_uuid": gpu_uuid.removeprefix("GPU-")}
            load_ragged_costs(calibration, identity=runtime_identity, draft=args.draft, workload=args.workload,
                              slots=slots, records=records, tokens=config["tokens"], plan_sha=args.mixed64_plan[1],
                              shared_prompt_kv=args.huginn_share_prompt_kv, allow_approximation=approximate)
        else:
            costs = layout_costs(calibration, identity=identity, depth=depth, draft_depth=args.draft,
                                 block=8, require_measured_layouts=True)
            lo, hi = bounds
            batch = args.batch
            if args.width_sweep is None:
                lo, hi, batch = min(lo, min(CONTEXTS)), max(hi, max(CONTEXTS) + BUDGET - 1), max(config["batch_sizes"])
            for table in costs.values():
                table.require_coverage(batch, lo, hi, (3, 8))
    if args.width_sweep is not None:
        width = load(args.width_sweep)
        check_device(width["identity"], borrowed=approximate)
        required_batch = args.batch if args.drift_collection else max(config["batch_sizes"])
        verify_width_artifact(width, identity or width["identity"], required_batch, config)
    return hashes


def verify_execution_anchor(report, source, *, model, profile, matrix_sha):
    """Pin executable source before opening a GPU or result-directory lease."""
    setup = report["setup"]
    mode = setup["mode"]
    if (report["status"] != "ok"
            or (mode, report.get("kind"), report["schema_version"]) not in (
                ("correctness_only", KIND, SCHEMA_VERSION),
                ("formal_paired_timing", None, 2),
            )
            or (setup["model"], _profile(setup), setup["matrix_sha256"], setup["gpu"])
            != (model, profile, matrix_sha, A800)):
        raise ValueError("Execution anchor must be an OK A800 correctness or timing artifact for this model, "
                         "matrix and attention profile")
    expected = _execution_source(setup)
    actual = _execution_source({"code_sha256": source})
    if expected != actual:
        old = setup["code_sha256"]
        changed = sorted(name for name in old.keys() | source.keys()
                         if name != "a800_summary.py" and old.get(name) != source.get(name))
        raise ValueError(f"Execution fingerprint differs from anchor ({expected} != {actual}): "
                         f"{', '.join(changed)}")
    return actual


def verify_ar_preflight(report, args, config, source, *, gpu_uuid, host, versions, backend_manifest=None):
    """Reuse only the untimed AR gate, when the target AR has identical inputs and geometry."""
    setup = report["setup"]
    methods = correctness_methods(config["speculative_methods"])
    model = args.model
    huginn = model == "huginn-3.5b"
    depth = HUGINN_DEPTH if huginn else OURO_DEPTH
    spec = config["models"][model]
    manifest = read_json(args.assets / "models" / MODELS[model] / "benchmark_manifest.json")
    expected = dict(
        mode="ar_preflight", model=model, workload=args.workload, batch=args.batch,
        backend="shared_eager_sglang_model_runner", model_manifest_sha256=manifest["manifest_sha256"],
        runtime=versions, host=host, gpu=A800, gpu_uuid=gpu_uuid.removeprefix("GPU-"),
        target_depth=depth, initial_state=HUGINN_INITIAL_STATE if huginn else None,
        backend_manifest_sha256=backend_manifest, dtype=spec["dtype"],
        tokens=config["tokens"], repeats=1, methods=[], planned_methods=methods,
        shared_ar_runs_per_case=1, hf_reference_role="independent_token_reference",
        comparison=config["comparison"], audit_target_logits=False,
    )
    if args.workload == "historical":
        expected.update(reference_sha256=None, reference_job_sha256=None)
    if ((report["kind"], report["schema_version"], report["status"]) != (PREFLIGHT, SCHEMA_VERSION, "ok")
            or not manifest["weights_verified"] or any(setup.get(key) != value for key, value in expected.items())
            or _profile(setup) != args.profile or _execution_source(setup) != _execution_source({"code_sha256": source})
            or any(k in setup for k in ("ouro_checkpoint_rmsnorm_sha256", "prefill_chunk_tokens", "sampling"))):
        raise ValueError("AR preflight identity differs from the current frozen run")
    cases, records = load_cell(config, dict(setup, repeats=config["repeats"]), args.assets, args.reference,
                               ar_preflight=True)
    _, (context, seed) = historical_records(config, args.assets, model, manifest["manifest_sha256"])
    rows, slots = arena_geometry(
        cases, records, batch=args.batch, depth=depth, draft=args.draft, tokens=config["tokens"],
        methods=methods, loopfill_nodes=16, share_prompt_kv=args.huginn_share_prompt_kv,
    )
    arena = dict(mapping_rows=rows, logical_kv_slots=slots, sglang_memory_fraction=args.sglang_memory_fraction,
                 shared_prompt_kv=args.huginn_share_prompt_kv,
                 layout="huginn_role_compact" if args.huginn_compact_kv else "rectangular")
    coda = None
    if huginn:
        prefills = method_prefills(methods, args.draft, depth, config["tokens"])
        coda = sorted({depth} | {d for prefill in prefills.values() for d in prefill.stored_readout_depths})
    if (setup["arena"], setup["coda_depths"], setup["context"], setup["seed"]) != (arena, coda, context, seed):
        raise ValueError("AR preflight arena, coda depths, context, or seed differs")
    return _verified_checks(report, setup, cases, records)


def verify_preflight_upstream(commit, pins):
    if not isinstance(commit, str) or len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Expected an exact preflight Git commit")
    for name, pin in pins.items():
        path = UPSTREAM[name].relative_to(ROOT)
        entry = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", commit, "--", str(path)],
                                        text=True).split()
        if entry != ["160000", "commit", pin, str(path)]:
            raise ValueError(f"AR preflight used a different upstream pin for {name}")


def build_steps(args, config):
    model = args.model
    spec = config["models"][model]
    huginn = model == "huginn-3.5b"
    preflight_proof = getattr(args, "ar_preflight_proof", None)
    collecting = getattr(args, "drift_collection", False)
    fast = getattr(args, "paired64", False)
    cohort = getattr(args, "paired64_cohort", None)
    plan = getattr(args, "mixed64_plan", None)
    cap = getattr(args, "calibration_context_cap", None)
    approximate = getattr(args, "approximate_packloop_costs", False)
    if (args.batch not in config["batch_sizes"] or args.draft not in spec["draft_depths"]
            or (args.workload == "independent") != ((cohort if fast else args.reference) is not None)
            or (fast and (args.reference is not None or collecting or args.preflight_only or preflight_proof))
            or ((cohort is not None or plan is not None) and not fast)
            or (args.huginn_backend_root is not None) != huginn
            or args.huginn_compact_kv and not huginn
            or args.huginn_share_prompt_kv and (not huginn or args.workload != "historical")
            or preflight_proof is not None and args.preflight_only
            or collecting and (args.preflight_only or preflight_proof is not None)
            or args.sglang_memory_fraction is not None and not 0 < args.sglang_memory_fraction < 1):
        raise ValueError("Invalid frozen cell, independent reference, or Huginn configuration")
    if cap is not None and (args.preflight_only or args.calibration is not None or args.width_sweep is None
                            or not CALIBRATION_CONTEXTS[0] < cap <= CALIBRATION_CONTEXTS[-1]):
        raise ValueError("Calibration context cap requires a new calibration and an existing width sweep "
                         f"and must be in ({CALIBRATION_CONTEXTS[0]}, {CALIBRATION_CONTEXTS[-1]}]")
    if approximate and not (fast and huginn and args.batch == 64 and plan is not None
                            and args.calibration is not None and args.width_sweep is not None
                            and args.huginn_compact_kv and args.profile == "native-packloop"):
        raise ValueError("Approximate PackLoop costs require native compact Huginn B=64 and frozen timing inputs")
    can_measure_width = model == "ouro-1.4b" and args.draft == 1
    if not (args.preflight_only or can_measure_width or args.width_sweep is not None):
        raise ValueError("Supply a same-GPU Ouro-1.4B depth-1 --width-sweep for this cell")
    ref = ["--reference", str(args.reference)] if args.reference else []
    if fast:
        ref = ["--a800-paired64"] + (["--paired64-cohort", str(cohort)] if cohort else [])
        if plan is not None:
            ref.extend(("--mixed64-plan", *plan))
    attention = list(PROFILES[args.profile])
    deterministic = ["--deterministic"] if spec["deterministic"] or attention else []
    memory = (["--sglang-memory-fraction", str(args.sglang_memory_fraction)]
              if args.sglang_memory_fraction is not None else [])
    backend = ["--huginn-backend-root", str(args.huginn_backend_root)] if huginn else []
    compact = ["--huginn-compact-kv"] if args.huginn_compact_kv else []
    shared_prompt = ["--huginn-share-prompt-kv"] if args.huginn_share_prompt_kv else []
    assets, model_root, out = map(str, (args.assets, args.assets / "models", args.directory))
    common = ["--a800-assets", assets, "--model", model, "--model-root", model_root,
              "--workload", args.workload, "--batch", str(args.batch), "--draft", str(args.draft),
              "--executor", config["executor"], "--loopfill-index", "indexed",
              *ref, *deterministic, *attention, *backend, *compact, *shared_prompt, *memory]
    steps = ([] if preflight_proof is not None or collecting or fast
             else [("preflight", BENCHMARK, [*common, "--a800-ar-preflight"])])
    if args.preflight_only:
        return steps

    calibration = str(args.calibration or args.directory / "calibration.json")
    width = str(args.width_sweep or args.directory / "width.json")
    if args.calibration is None:
        batches, contexts = calibration_grid(args, config)
        steps.append(("calibration", CALIBRATE, [
            "--model", model, "--model-root", model_root, "--draft-depth", str(args.draft),
            "--batches", *map(str, batches), "--contexts", *map(str, contexts),
            *deterministic, *attention, *backend, *compact, *memory,
            "--widths", *map(str, CALIBRATION_WIDTHS), "--block", str(CALIBRATION_BLOCK),
        ]))
    if args.width_sweep is None:
        steps.append(("width", WIDTH, ["--assets", assets, "--calibration", calibration,
                                      "--max-batch", str(max(config["batch_sizes"])), *attention]))
    qualified = [*common, "--packloop-calibration", calibration, "--packloop-width-sweep", width]
    if approximate:
        qualified.append("--approximate-packloop-costs")
    if fast:
        return [*steps, ("single-pass", BENCHMARK, qualified)]
    if collecting:
        return [*steps, ("drift-timing", BENCHMARK, [*qualified, "--a800-drift-collection"])]
    steps += [
        ("correctness", BENCHMARK, [*qualified, "--correctness-only"]),
        ("timing", BENCHMARK, [*qualified, "--verified-correctness", f"{out}/correctness.json"]),
        ("summary", SUMMARY, ["--assets", assets, "--correctness", f"{out}/correctness.json",
                              "--timing", str(stage_output(args.directory, "timing")), *ref]),
    ]
    return steps


@contextmanager
def lease_directory(directory):
    """Prevent two workers from publishing to the same result directory."""
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            flock(fd, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("A cell runner already owns this result directory") from error
        yield fd
    finally:
        os.close(fd)


def query_gpu(index):
    fields = "index,uuid,memory.used,utilization.gpu"
    lines = subprocess.check_output(
        ["nvidia-smi", "-i", str(index), f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True,
    ).strip().splitlines()
    if len(lines) != 1:
        raise ValueError("Expected exactly one physical GPU")
    gpu, uuid, memory, utilization = (part.strip() for part in lines[0].split(","))
    if gpu != str(index) or not uuid.startswith("GPU-") or not uuid[4:].replace("-", "").isalnum():
        raise ValueError("GPU index or UUID could not be verified")
    return uuid, int(memory), int(utilization)


def query_gpu_capacity(uuid):
    fields = "uuid,memory.total"
    line = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True,
    ).strip()
    measured_uuid, mib = (part.strip() for part in line.split(","))
    if measured_uuid != uuid or not mib.isascii() or not mib.isdecimal() or int(mib) <= 0:
        raise ValueError("GPU total memory does not match the selected physical card")
    return int(mib) * 1024 ** 2


@contextmanager
def lease_idle_gpu(index, *, wait_seconds=0):
    """Retry busy admission without holding a GPU lock between attempts."""
    deadline = monotonic() + wait_seconds
    uuid = None
    while True:
        observed, memory, utilization = query_gpu(index)
        if uuid is not None and observed != uuid:
            raise ValueError("GPU identity changed during admission")
        uuid = observed
        reason = "GPU must be idle at admission"
        # Some A800 drivers report 1 MiB on an otherwise unused card. Allow
        # only this tiny reservation; still require zero utilization, the
        # same sample after locking, and an empty compute-process list.
        if memory in (0, 1) and utilization == 0:
            lock = GPU_LOCK_ROOT / f".loopspec-cell-{uuid}.lock"
            with lock.open("a") as stream:
                try:
                    flock(stream, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    reason = "A cell runner already owns this physical GPU"
                else:
                    observed, memory, utilization = query_gpu(index)
                    if observed != uuid:
                        raise ValueError("GPU identity changed during admission")
                    if memory in (0, 1) and utilization == 0:
                        processes = subprocess.check_output(
                            ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                             "--format=csv,noheader,nounits"], text=True,
                        )
                        if not processes.strip():
                            yield uuid, stream.fileno()
                            return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise ValueError(reason)
        sleep(min(remaining, GPU_ADMISSION_POLL_SECONDS))
        if monotonic() >= deadline:
            raise ValueError(reason)


def verify_upstream(huginn):
    pins = {}
    for name in ("loopspec", "copyloop") if huginn else ("loopspec",):
        path = UPSTREAM[name]
        entry = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-tree", "HEAD", "--", str(path.relative_to(ROOT))], text=True,
        ).split()
        if len(entry) != 4 or entry[:2] != ["160000", "commit"]:
            raise ValueError(f"Missing committed gitlink for {name}")
        pin = entry[2]
        current_root = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"], text=True,
        ).strip()
        if (Path(current_root).resolve() != path.resolve() or git_revision(path) != pin
                or subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip()):
            raise ValueError(f"Use the clean, pinned checkout of {name} ({pin})")
        pins[name] = pin
    return pins


def run_steps(directory, steps, manifest, run):
    """Resume only the benchmark's digest-verified complete-case checkpoints."""
    path = directory / "pipeline.json"
    if path.exists():
        state = read_json(path)
        if state["manifest"] != manifest:
            raise ValueError("The pipeline directory belongs to a different GPU, code, or command")
    else:
        if any(directory.iterdir()):
            raise ValueError("Use a new directory for this cell")
        state = dict(manifest=manifest, status="running", completed=[])
        write_json(path, state)
    done = state["completed"]
    # JSON round-trips the ordered prefix and every completed artifact digest.
    if [row["name"] for row in done] != [name for name, _, _ in steps[:len(done)]]:
        raise ValueError("Invalid pipeline checkpoint order")
    for row in done:
        if sha256_file(stage_output(directory, row["name"])) != row["sha256"]:
            raise ValueError(f"Completed artifact changed: {row['name']}")
    if state["status"] == "ok":
        if len(done) != len(steps):
            raise ValueError("Terminal pipeline has incomplete stages")
        return 0
    if state["status"] == "mismatch":
        if (len(done) == len(steps) or state["stage"] != steps[len(done)][0]
                or sha256_file(stage_output(directory, state["stage"])) != state["artifact_sha256"]):
            raise ValueError("Terminal mismatch artifact changed")
        return 1
    for name, module, options in steps[len(done):]:
        output = stage_output(directory, name)
        command = [sys.executable, "-u", "-m", module, *options, "--output", str(output)]
        if output.exists():
            report = read_json(output)
            if module == BENCHMARK and report.get("status") in ("running", "failed"):
                command.append("--resume")
            else:
                raise ValueError(f"{name} output exists without a matching completed record: {output}")
        state.update(status="running", stage=name)
        state.pop("exit_code", None)
        state.pop("failure", None)
        write_json(path, state)
        log = directory / f"{name}.log"
        offset = log.stat().st_size if log.is_file() else 0
        rc = run(name, command)
        failure = stage_failure(log, offset, rc)
        if failure["kind"] != "stage_error":
            # A failed worker may leave a partial output; it cannot override an explicit process failure.
            state.update(status="failed", exit_code=rc, failure=failure)
            write_json(path, state)
            return rc
        report = read_json(output) if output.is_file() else {}
        if rc == 1 and report.get("status") == "mismatch":
            state.update(status="mismatch", artifact_sha256=sha256_file(output))
        elif rc != 0 or not report or module != CALIBRATE and report.get("status") != "ok":
            state.update(status="failed", exit_code=rc, failure=failure)
            write_json(path, state)
            return rc or 2
        else:
            done.append(dict(name=name, sha256=sha256_file(output)))
        write_json(path, state)
        if state["status"] == "mismatch":
            return 1
    state.update(status="ok", stage=None)
    write_json(path, state)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    config = read_json(CONFIG)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--model", choices=config["models"], required=True)
    parser.add_argument("--workload", choices=("historical", "independent"), required=True)
    parser.add_argument("--batch", type=int, choices=config["batch_sizes"], required=True)
    parser.add_argument("--draft", type=int, required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--gpu", type=int, choices=(4, 5, 6, 7), required=True)
    parser.add_argument("--gpu-admission-wait-seconds", type=int, default=15, metavar="SECONDS",
                        help="Wait up to this many seconds for idle GPU admission (default 15, use 0 to fail fast)")
    parser.add_argument("--reference", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--single-pass", "--paired64", dest="paired64", action="store_true",
                      help="At most 64 distinct cases, once per arm, SGLang AR only (normal default)")
    mode.add_argument("--legacy-repeats", action="store_true",
                      help="Explicitly opt into the archived repeated-timing and reference protocol")
    parser.add_argument("--paired64-cohort", type=Path, help="Frozen expanded input panel for --single-pass")
    parser.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"), help="Frozen 64 runs across batch tiers")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--approximate-packloop-costs", action="store_true",
                        help="Allow a partial historical or same-model A800 borrowed Huginn B=64 cost table")
    parser.add_argument("--width-sweep", type=Path)
    parser.add_argument("--calibration-context-cap", type=int,
                        help="Override the frozen context bound for new calibration with a saved width sweep")
    parser.add_argument("--execution-anchor", type=Path,
                        help="Require the same execution-source fingerprint as this completed A800 artifact")
    parser.add_argument("--ar-preflight-proof", type=Path,
                        help="Reuse an audited same-geometry AR-only preflight, not method correctness or timing")
    parser.add_argument("--huginn-backend-root", type=Path)
    parser.add_argument("--huginn-compact-kv", action="store_true")
    parser.add_argument("--huginn-share-prompt-kv", action="store_true")
    parser.add_argument("--sglang-memory-fraction", type=float)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--drift-collection", action="store_true",
                      help="Run legacy numerical-drift collection; do not certify speedups")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--directory", type=project_path, required=True)
    args = parser.parse_args()
    args.paired64 = not (args.legacy_repeats or args.preflight_only or args.drift_collection)
    if args.paired64 and (args.reference is not None or args.ar_preflight_proof is not None):
        parser.error("Single-pass uses only shared SGLang AR; legacy references require --legacy-repeats")
    if not 0 <= args.gpu_admission_wait_seconds <= 300:
        parser.error("--gpu-admission-wait-seconds must be between 0 and 300")
    for field in ("assets", "reference", "paired64_cohort", "calibration", "width_sweep", "execution_anchor", "huginn_backend_root",
                  "ar_preflight_proof"):
        if value := getattr(args, field):
            setattr(args, field, value.resolve())
    try:
        if args.mixed64_plan is not None:
            args.mixed64_plan[0] = str(Path(args.mixed64_plan[0]).resolve())
        steps = build_steps(args, config)
        check_calibration = args.calibration is not None and not args.preflight_only
        bound_generated = uses_frozen_calibration_bound(args)
        need_bounds = check_calibration or bound_generated
        reference_inputs, bounds, frozen = {}, None, None
        if args.paired64:
            records, cases = paired64.load_cases(config, args.assets, args.paired64_cohort,
                                                 args.model, args.workload, args.batch)
            if args.mixed64_plan is not None:
                slots = paired64.frozen_slots(args.mixed64_plan, config, args.model, args.workload, args.batch, records, cases)
                frozen = slots, records
                reference_inputs[args.mixed64_plan[0]] = args.mixed64_plan[1]
            bounds = context_bounds(records, config["tokens"])
            reference_inputs[str(args.assets / config["canonical"]["path"])] = config["canonical"]["sha256"]
            if args.paired64_cohort is not None:
                reference_inputs[str(args.paired64_cohort)] = config["independent_cohort_sha256"]
        elif args.reference is not None:
            if need_bounds:
                reference_inputs, bounds = verify_independent_reference(args, config, include_bounds=True)
            else:
                reference_inputs = verify_independent_reference(args, config)
        if need_bounds and bounds is None:
            manifest = read_json(args.assets / "models" / MODELS[args.model] / "benchmark_manifest.json")
            historical, _ = historical_records(config, args.assets, args.model, manifest["manifest_sha256"])
            bounds = context_bounds(historical, config["tokens"])
        if bound_generated:
            args.calibration_context_cap = frozen_calibration_context_cap(bounds, args.calibration_context_cap)
            steps = build_steps(args, config)
        packloop_inputs = {}
        packloop_gpu = None
        if not args.preflight_only and (check_calibration or args.width_sweep is not None):
            packloop_gpu, _, _ = query_gpu(args.gpu)
            if args.model == "huginn-3.5b" and args.calibration is None:
                verify_generated_huginn_calibration_budget(args, config, packloop_gpu)
            packloop_inputs = verify_packloop_inputs(args, config, packloop_gpu, bounds, frozen=frozen)
        source = {}
        if args.execution_anchor or args.ar_preflight_proof or not args.dry_run:
            source = {p.name: sha256_file(p) for p in (ROOT / "bench/recurrent").glob("*.py")}
        if args.execution_anchor is not None:
            verify_execution_anchor(read_json(args.execution_anchor), source, model=args.model,
                                    profile=args.profile, matrix_sha=sha256_file(CONFIG))
        huginn = args.model == "huginn-3.5b"
        upstream = verify_upstream(huginn) if args.ar_preflight_proof or not args.dry_run else None
        preflight_inputs = {}
        if args.ar_preflight_proof:
            gpu_uuid, _, _ = query_gpu(args.gpu)
            backend_manifest = None
            if huginn:
                from bench.recurrent.sglang_huginn import verify_huginn_backend

                backend_manifest = verify_huginn_backend(
                    args.huginn_backend_root, loopspec_commit=upstream["loopspec"], copyloop_commit=upstream["copyloop"],
                )
            proof_bytes = args.ar_preflight_proof.read_bytes()
            proof = decode_json_bytes(args.ar_preflight_proof, proof_bytes)
            verify_preflight_upstream(proof["setup"]["git_commit"], upstream)
            verify_ar_preflight(
                proof, args, config, source, gpu_uuid=gpu_uuid, host=socket.gethostname(),
                versions={pkg: version(pkg) for pkg in ("torch", "triton", "transformers", "sglang")},
                backend_manifest=backend_manifest,
            )
            preflight_inputs[str(args.ar_preflight_proof)] = sha256(proof_bytes).hexdigest()
        if args.dry_run:
            import shlex
            for name, module, options in steps:
                print(shlex.join([sys.executable, "-m", module, *options,
                                  "--output", str(stage_output(args.directory, name))]))
            return 0
        inputs = [value for value in (args.reference, args.calibration, args.width_sweep, args.execution_anchor)
                  if value]
        if args.reference:
            inputs.append(args.reference.with_suffix(".job.json"))
        input_hashes = {str(p): sha256_file(p) for p in inputs}
        if args.paired64:
            input_hashes.update({path: sha256_file(Path(path)) for path in reference_inputs})
        if any(input_hashes[path] != value for path, value in (reference_inputs | packloop_inputs).items()):
            raise ValueError("Benchmark input changed after verification")
        with (lease_directory(args.directory) as output_fd,
              lease_idle_gpu(args.gpu, wait_seconds=args.gpu_admission_wait_seconds) as (uuid, gpu_fd)):
            if (packloop_gpu is not None and uuid != packloop_gpu) or (args.ar_preflight_proof and uuid != gpu_uuid):
                raise ValueError("GPU identity changed after artifact verification")
            input_hashes |= preflight_inputs
            if any(sha256_file(Path(path)) != value for path, value in input_hashes.items()):
                raise ValueError("Benchmark input changed before GPU admission")
            manifest = dict(
                gpu_uuid=uuid, steps=[[name, module, options] for name, module, options in steps],
                driver_sha256=sha256_file(Path(__file__)), matrix_sha256=sha256_file(CONFIG),
                git_commit=git_revision(ROOT), code_sha256=source, upstream=upstream,
                inputs=input_hashes,
            )
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                       OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")

            def run(name, command):
                print(f"{uuid} {name}: {args.directory / f'{name}.log'}", flush=True)
                with (args.directory / f"{name}.log").open("a") as log:
                    # An orphaned child must retain both leases until it stops writing.
                    return subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                          pass_fds=(output_fd, gpu_fd)).returncode

            return run_steps(args.directory, steps, manifest, run)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
