"""Single frozen B64 development group per upload mode, each with common AR."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from bench.common import ROOT, git_revision, write_json, read_json
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.forest_evaluation import execute_cell
from bench.recurrent.pinned_metadata import set_pinned_metadata
from bench.recurrent.runtime import Request
from scripts.a800_failure import memory_failure
from scripts.probe_forest import canonical_free_slot_placement
from scripts.probe_huginn_operator_modes import (
    archive_mode, execution_environment, gpu_apps, load_executor, selected_inputs)
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.run_forest_mixed64 import configure_execution
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu

MODES = ("blocking", "pinned")
METHODS = ("ar", "wavefront", "forest_full")


def worker(args, plan, cell, records, slots, option):
    import torch
    mode = args.worker_mode
    out = args.output / mode
    with lease_directory(out.with_name(mode + ".lease")), lease_idle_gpu(
            args.gpu, wait_seconds=60) as (uuid, _):
        if args.expected_gpu_uuid and uuid != args.expected_gpu_uuid:
            raise ValueError("Keep the same physical GPU for both upload modes")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        if str(torch.cuda.get_device_properties(0).uuid) != uuid.removeprefix("GPU-"):
            raise ValueError("CUDA device differs from the admitted physical GPU")
        out.mkdir()
        write_json(out / "progress.json", dict(stage="model_load", pid=os.getpid(), gpu_uuid=uuid))
        executor, backend, options = load_executor(args.root, plan, cell, option, "deterministic")
        uploader = set_pinned_metadata(executor, mode == "pinned")
        header = dict(kind="huginn-pinned-metadata-development-v1", mode=mode,
            code_commit=git_revision(ROOT), cell=cell, options=options, backend_hash=backend,
            gpu_uuid=uuid, tokens=128, warmup=4, diagnostic_only=True, formal64=False,
            fixed64_plan_sha256=ORIGINAL_FROZEN_SHA, timed_executions_per_successful_arm=1,
            execution_environment=execution_environment(args.root))
        write_json(out / "setup.json", header)
        for method in METHODS:
            write_json(out / "progress.json", dict(stage="warmup", arm=method, pid=os.getpid()))
            spec = cell["arms"][method]
            canonical_free_slot_placement(executor)
            runtime = configure_execution(executor, cell, spec)
            requests = [Request(f"warmup/{i}", records[k][0], 4) for i, k in enumerate(slots[0])]
            run_arm(runtime, requests, spec["implementation"], 8, target_depth=32,
                    forest=spec.get("config"), trace_admissions=False)
        observations, upload_work = [], []
        def measure(requests, method):
            spec = cell["arms"][method]
            canonical_free_slot_placement(executor)
            runtime = configure_execution(executor, cell, spec)
            before = gpu_apps(uuid)
            initial = uploader.snapshot() if uploader else None
            write_json(out / "progress.json", dict(stage="measure", arm=method, pid=os.getpid()))
            packet, sequences = measure_fixed_arm(runtime, requests, None, spec["implementation"], 8,
                torch.cuda.synchronize, torch.cuda.max_memory_allocated,
                torch.cuda.reset_peak_memory_stats, target_depth=32, require_full_batch=True,
                formal=True, shared_ar_only=True, forest=spec.get("config"))
            observations.append(dict(arm=method, external_gpu_pids_before=before,
                                      external_gpu_pids_after=gpu_apps(uuid)))
            upload_work.append(dict(arm=method, before=initial,
                                     after=uploader.snapshot() if uploader else None))
            write_json(out / "concurrency.json", observations)
            write_json(out / "uploads.json", upload_work)
            return packet, sequences
        result = execute_cell(out / "timing", header, slots, records, 128, METHODS[1:],
                              measure, share_prompt_kv=False)
        set_pinned_metadata(executor, False)
        write_json(out / "progress.json", dict(stage="complete", status=result["status"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--worker-mode", choices=MODES)
    cli.add_argument("--expected-gpu-uuid")
    args = cli.parse_args()
    args.batch = 64
    if ROOT != args.root.resolve() / "research/repo" or not args.output.resolve().is_relative_to(ROOT / "results"):
        raise ValueError("Use the H800 independent research checkout")
    plan, cell, records, slots, option = selected_inputs(args.root, 64)
    if args.worker_mode:
        return worker(args, plan, cell, records, slots, option)
    if args.output.exists():
        raise ValueError("Keep prior experimental outputs")
    args.output.mkdir(parents=True)
    write_json(args.output / "inputs.json", dict(source=git_revision(ROOT), batch=64,
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, samples=slots[0],
        input_tokens=[records[k][0] for k in slots[0]], methods=METHODS, modes=MODES,
        groups_per_mode=1, output_tokens_per_request=128, warmup=4,
        timings_per_successful_arm=1, no_new_calibration=True, formal64=False,
        execution_environment=execution_environment(args.root)))
    write_json(args.output / "archive-per-group/catalog.json", dict(groups=[], errors=[]))
    pinned = None
    for mode in MODES:
        command = [sys.executable, "-u", "-m", "scripts.probe_huginn_pinned_metadata",
            "--root", str(args.root), "--output", str(args.output), "--gpu", str(args.gpu),
            "--worker-mode", mode]
        if pinned:
            command += ["--expected-gpu-uuid", pinned]
        with (args.output / (mode + ".log")).open("xb") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT)
            write_json(args.output / "status.json", dict(stage="actual_work", mode=mode,
                pid=child.pid, controller_pid=os.getpid(), gpu_holders_started=0))
            rc = child.wait()
        if rc:
            lines = (args.output / (mode + ".log")).read_text(errors="replace").splitlines()
            signals = [s for line in lines if (s := memory_failure(line))]
            (args.output / mode).mkdir(exist_ok=True)
            write_json(args.output / mode / "failure.json", dict(returncode=rc,
                signal=signals[-1] if signals else None, stage="model_or_measurement"))
            archive_mode(args, mode, "failed")
            write_json(args.output / "status.json", dict(stage="failed", mode=mode))
            return
        pinned = read_json(args.output / mode / "setup.json")["gpu_uuid"]
        archive_mode(args, mode, "complete")
    write_json(args.output / "status.json", dict(stage="complete", gpu_uuid=pinned,
        formal64=False, observed_at=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    main()
