"""Plan a separate numerical-drift collection for a sealed strict mismatch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import decode_json_bytes, digest, git_revision, read_json
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_shared_a800 import A800, _profile
from scripts.run_shared_a800_cell import BENCHMARK, CALIBRATION_CONTEXTS, query_gpu, stage_output


GATES = {
    "preflight": ("--a800-ar-preflight", "ar_preflight"),
    "correctness": ("--correctness-only", "correctness_only"),
    "timing": ("--verified-correctness", "formal_paired_timing"),
}


def parse_benchmark(options):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for name in (
        "a800-assets", "model", "model-root", "workload", "batch", "draft", "executor", "loopfill-index",
    ):
        parser.add_argument(f"--{name}", required=True)
    for name in (
        "reference", "huginn-backend-root", "sglang-memory-fraction",
        "packloop-calibration", "packloop-width-sweep", "verified-correctness",
    ):
        parser.add_argument(f"--{name}")
    for name in (
        "deterministic", "native-packloop-attention", "unified-decode-attention",
        "huginn-compact-kv", "huginn-share-prompt-kv", "a800-ar-preflight", "correctness-only",
    ):
        parser.add_argument(f"--{name}", action="store_true")
    # This is a frozen driver command, not general user input. Repeated flags would
    # make the original and reconstructed identities ambiguous.
    flags = [value for value in options if value.startswith("--")]
    if len(flags) != len(set(flags)):
        raise ValueError("Repeated archived benchmark flags")
    try:
        args, extra = parser.parse_known_args(options)
    except argparse.ArgumentError as error:
        raise ValueError(f"Invalid archived benchmark arguments: {error}") from error
    if extra:
        raise ValueError(f"Unsupported archived benchmark arguments: {extra}")
    return args


def build_retry(pipeline, repository, output, gpu, device, *, width_sweep=None, execution_repo=None):
    pipeline, repository, output = (path.resolve() for path in (pipeline, repository, output))
    execution_repo = execution_repo.resolve() if execution_repo is not None else repository
    if (pipeline.name != "pipeline.json" or not pipeline.is_relative_to(repository)
            or not output.is_relative_to(execution_repo) or output.exists()
            or output.is_relative_to(pipeline.parent)):
        raise ValueError("Use a fresh output directory outside the original cell, in the selected execution checkout")
    raw = pipeline.read_bytes()
    state = decode_json_bytes(pipeline, raw)
    stage = state["stage"]
    if state["status"] != "mismatch" or stage not in GATES:
        raise ValueError("Only a terminal strict token mismatch can be retried as drift")
    manifest = state["manifest"]
    steps = manifest["steps"]
    names = [entry[0] for entry in steps]
    if names != ["preflight"] and not re.fullmatch(
            r"(preflight )?(calibration )?(width )?correctness timing summary", " ".join(names)):
        raise ValueError("Not a strict A800 pipeline")
    index = names.index(stage)
    if [row["name"] for row in state["completed"]] != names[:index]:
        raise ValueError("Invalid strict pipeline stage history")
    hashes = {row["name"]: row["sha256"] for row in state["completed"]}
    for name, expected in hashes.items():
        if sha256_file(stage_output(pipeline.parent, name)) != expected:
            raise ValueError(f"Archived {name} artifact changed")
    mismatch = stage_output(pipeline.parent, stage)
    failure_bytes = mismatch.read_bytes()
    if sha256(failure_bytes).hexdigest() != state["artifact_sha256"]:
        raise ValueError("Archived mismatch artifact changed")
    report = decode_json_bytes(mismatch, failure_bytes)
    setup = report["setup"]
    uuid, _, _ = device
    if (report["status"] != "mismatch" or setup["mode"] != GATES[stage][1]
            or setup["gpu"] != A800 or setup["gpu_uuid"] != uuid.removeprefix("GPU-")
            or manifest["gpu_uuid"] != uuid or setup["git_commit"] != manifest["git_commit"]
            or setup["code_sha256"] != manifest["code_sha256"] or setup["matrix_sha256"] != manifest["matrix_sha256"]):
        raise ValueError("Retry must preserve the archived A800 card and execution snapshot")
    current_code = {path.name: sha256_file(path) for path in (repository / "bench/recurrent").glob("*.py")}
    if (git_revision(repository) != manifest["git_commit"] or current_code != manifest["code_sha256"]
            or sha256_file(repository / "configs" / CONFIG.name) != manifest["matrix_sha256"]):
        raise ValueError("Use the exact archived checkout without benchmark edits")
    for path, expected in manifest["inputs"].items():
        if sha256_file(Path(path)) != expected:
            raise ValueError(f"Archived input changed: {path}")

    # The strict plan already records the calibrated inputs it intended to use.
    qualified = "correctness" in names
    source = steps[names.index("correctness")] if qualified else steps[index]
    if source[1] != BENCHMARK or steps[index][1] != BENCHMARK:
        raise ValueError("Expected a strict benchmark command")
    archived = parse_benchmark(source[2])
    actual_gate = parse_benchmark(steps[index][2])
    for plan, gate in ((archived, "correctness" if qualified else stage), (actual_gate, stage)):
        enabled = [flag for flag, _ in GATES.values() if getattr(plan, flag[2:].replace("-", "_"))]
        if enabled != [GATES[gate][0]]:
            raise ValueError("Unexpected archived correctness gate")
    profile = _profile(setup)
    assets = Path(archived.a800_assets)
    same_geometry = (
        archived.model == setup["model"] and archived.workload == setup["workload"]
        and int(archived.batch) == setup["batch"] and int(archived.draft) == setup["draft"]
        and archived.native_packloop_attention == (profile == "native-packloop")
        and archived.unified_decode_attention == (profile == "unified-decode")
        and archived.deterministic is setup["deterministic"]
        and archived.huginn_compact_kv == (setup["arena"]["layout"] == "huginn_role_compact")
        and archived.huginn_share_prompt_kv is setup["arena"]["shared_prompt_kv"]
        and (float(archived.sglang_memory_fraction) if archived.sglang_memory_fraction is not None else None)
        == setup["arena"]["sglang_memory_fraction"]
        and archived.executor == "sglang_model_runner" and archived.loopfill_index == "indexed"
        and Path(archived.model_root) == assets / "models"
    )
    geometry_keys = (
        "a800_assets", "model", "model_root", "workload", "batch", "draft", "executor", "loopfill_index",
        "reference", "deterministic", "native_packloop_attention", "unified_decode_attention",
        "huginn_backend_root", "huginn_compact_kv", "huginn_share_prompt_kv", "sglang_memory_fraction",
    )
    if not same_geometry or any(getattr(archived, key) != getattr(actual_gate, key) for key in geometry_keys):
        raise ValueError("Archived arguments disagree with the failed benchmark")
    if archived.reference is not None:
        ref = Path(archived.reference)
        for path, key in ((ref, "reference_sha256"), (ref.with_suffix(".job.json"), "reference_job_sha256")):
            if not setup.get(key) or manifest["inputs"].get(str(path)) != setup[key]:
                raise ValueError("Frozen reference is not bound to the archived job")

    def saved(value, name):
        if value is None:
            return None
        path = Path(value).resolve()
        if str(path) in manifest["inputs"]:
            return path
        if path != stage_output(pipeline.parent, name):
            raise ValueError(f"Unbound archived {name} path")
        return path if name in hashes else None

    calibration = saved(archived.packloop_calibration, "calibration")
    width = saved(archived.packloop_width_sweep, "width")
    cap = None
    if calibration is None and "calibration" in names:
        options = steps[names.index("calibration")][2]
        start = options.index("--contexts") + 1
        stop = next((i for i in range(start, len(options)) if options[i].startswith("--")), len(options))
        contexts = tuple(map(int, options[start:stop]))
        if contexts != CALIBRATION_CONTEXTS:
            if not contexts or contexts[0] != CALIBRATION_CONTEXTS[0] or contexts != tuple(
                    n for n in CALIBRATION_CONTEXTS if n < contexts[-1]) + (contexts[-1],):
                raise ValueError("Cannot reconstruct the planned calibration grid")
            cap = contexts[-1]
    if width_sweep is not None:
        if width is not None:
            raise ValueError("Cannot replace the archived width sweep")
        width = width_sweep.resolve()
        width_artifact = read_json(width)
        identity = width_artifact["identity"]
        if (identity["gpu_uuid"] != uuid.removeprefix("GPU-")
                or bool(identity.get("native_packloop_sha256")) != (profile == "native-packloop")
                or bool(identity.get("unified_decode_sha256")) != (profile == "unified-decode")):
            raise ValueError("Width sweep must use the archived GPU and attention profile")
    if width is None and (archived.model, archived.draft) != ("ouro-1.4b", "1"):
        raise ValueError("Supply a same-card --width-sweep for this preflight-only mismatch")
    command = [
        "-u", "scripts/run_shared_a800_cell.py", "--assets", str(assets), "--model", archived.model,
        "--workload", archived.workload, "--batch", archived.batch, "--draft", archived.draft,
        "--profile", profile, "--gpu", str(gpu), "--directory", str(output), "--drift-collection",
    ]
    for name, value in (
        ("reference", archived.reference), ("huginn-backend-root", archived.huginn_backend_root),
        ("sglang-memory-fraction", archived.sglang_memory_fraction), ("calibration", calibration),
        ("width-sweep", width), ("calibration-context-cap", cap),
    ):
        if value is not None:
            command.extend((f"--{name}", str(value)))
    for name in ("huginn-compact-kv", "huginn-share-prompt-kv"):
        if getattr(archived, name.replace("-", "_")):
            command.append(f"--{name}")
    return dict(
        kind="shared_a800_drift_retry_plan", source_pipeline=str(pipeline),
        source_pipeline_sha256=sha256(raw).hexdigest(), source_stage=stage,
        source_mismatch_sha256=state["artifact_sha256"], gpu_uuid=uuid,
        source_git_commit=manifest["git_commit"], cwd=str(execution_repo), python_args=command,
        source_execution_sha256=digest({k: v for k, v in current_code.items() if k != "a800_summary.py"}),
        packloop_inputs={str(path): sha256_file(path) for path in (width, calibration) if path is not None},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int, choices=(4, 5, 6, 7))
    parser.add_argument("--width-sweep", type=Path)
    parser.add_argument("--execution-repo", type=Path,
                        help="Explicit clean checkout for a separately fingerprinted rerun of a legacy gate")
    args = parser.parse_args()
    try:
        repo = Path(subprocess.check_output(
            ["git", "-C", str(args.pipeline.resolve().parent), "rev-parse", "--show-toplevel"], text=True,
        ).strip())
        plan = build_retry(args.pipeline, repo, args.directory, args.gpu, query_gpu(args.gpu),
                           width_sweep=args.width_sweep, execution_repo=args.execution_repo)
        execution = Path(plan["cwd"])
        driver = execution / "scripts/run_shared_a800_cell.py"
        if b"--drift-collection" not in driver.read_bytes():
            raise ValueError("Archived driver predates drift collection; specify a supported --execution-repo")
        if subprocess.check_output(["git", "-C", str(execution), "status", "--porcelain",
                                    "--untracked-files=no"], text=True).strip():
            raise ValueError("Use a clean execution checkout")
        source = {p.name: sha256_file(p) for p in (execution / "bench/recurrent").glob("*.py")
                  if p.name != "a800_summary.py"}
        plan.update(execution_git_commit=git_revision(execution), execution_driver_sha256=sha256_file(driver),
                    execution_sha256=digest(source), same_checkout=execution == repo)
        result = subprocess.run([sys.executable, *plan["python_args"], "--dry-run"], cwd=execution,
                                text=True, capture_output=True, check=False)
        if result.returncode:
            raise ValueError(f"Recovery driver rejected the plan: {result.stderr.strip()}")
        plan["validated_commands"] = result.stdout.splitlines()
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    sys.exit(main())
