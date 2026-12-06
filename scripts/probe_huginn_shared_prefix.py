"""One frozen development batch with optional read-only prefix-load reuse."""
import argparse
import json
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
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.probe_huginn_operator_modes import (
    archive_mode, execution_environment, gpu_apps, load_executor, selected_inputs)
from scripts.run_forest_mixed64 import configure_execution
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu

METHODS = ("ar", "wavefront", "forest_full")


def worker(args, plan, cell, records, slots, option):
    import torch
    from bench.recurrent.shared_prefix_decode import install_shared_prefix_decode
    from bench.recurrent.shared_prefix_witness import qualify_shared_prefix

    out = args.output / "prefix"
    with lease_directory(out.with_name("prefix.lease")), lease_idle_gpu(
            args.gpu, wait_seconds=60) as (uuid, _):
        if uuid != args.expected_gpu_uuid:
            raise ValueError("Keep the physical GPU of the archived pinned control")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        if str(torch.cuda.get_device_properties(0).uuid) != uuid.removeprefix("GPU-"):
            raise ValueError("CUDA device differs from the admitted physical GPU")
        out.mkdir()
        write_json(out / "progress.json", dict(stage="kernel_qualification", pid=os.getpid()))
        write_json(out / "kernel-witness.json", qualify_shared_prefix())
        write_json(out / "progress.json", dict(stage="model_load", pid=os.getpid()))
        executor, backend, options = load_executor(args.root, plan, cell, option, "deterministic")
        uploader = set_pinned_metadata(executor, True)
        adapter = install_shared_prefix_decode(executor)
        header = dict(kind="huginn-shared-prefix-development-v1",
            code_commit=git_revision(ROOT), cell=cell, options=options, backend_hash=backend,
            gpu_uuid=uuid, tokens=128, warmup=4, diagnostic_only=True, formal64=False,
            fixed64_plan_sha256=ORIGINAL_FROZEN_SHA, timed_executions_per_successful_arm=1,
            pinned_metadata=True, shared_prefix_decode=True,
            control_run=f"huginn-pinned-metadata-b{args.batch}-20261206-v1",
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
        if adapter.calls < 1:
            raise ValueError("Warmup did not dispatch the new prefix kernel; do not time an inactive adapter")
        observations, counters = [], []

        def measure(requests, method):
            spec = cell["arms"][method]
            canonical_free_slot_placement(executor)
            runtime = configure_execution(executor, cell, spec)
            before, initial = gpu_apps(uuid), adapter.snapshot()
            write_json(out / "progress.json", dict(stage="measure", arm=method, pid=os.getpid()))
            packet, sequences = measure_fixed_arm(runtime, requests, None, spec["implementation"], 8,
                torch.cuda.synchronize, torch.cuda.max_memory_allocated,
                torch.cuda.reset_peak_memory_stats, target_depth=32, require_full_batch=True,
                formal=True, shared_ar_only=True, forest=spec.get("config"))
            if method != "ar" and adapter.calls <= initial["attention_calls"]:
                raise ValueError("Measured speculative method did not dispatch prefix reuse")
            observations.append(dict(arm=method, external_gpu_pids_before=before,
                                      external_gpu_pids_after=gpu_apps(uuid)))
            counters.append(dict(arm=method, before=initial, after=adapter.snapshot(),
                                 uploader=uploader.snapshot()))
            write_json(out / "concurrency.json", observations)
            write_json(out / "reuse.json", counters)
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
    cli.add_argument("--batch", type=int, choices=(64,), default=64)
    cli.add_argument("--expected-gpu-uuid", required=True)
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    if ROOT != args.root.resolve() / "research/repo" or not args.output.resolve().is_relative_to(ROOT / "results"):
        raise ValueError("Use the H800 independent research checkout")
    plan, cell, records, slots, option = selected_inputs(args.root, args.batch)
    if args.worker:
        return worker(args, plan, cell, records, slots, option)
    if args.output.exists():
        raise ValueError("Preserve earlier experimental attempts")
    args.output.mkdir(parents=True)
    write_json(args.output / "inputs.json", dict(source=git_revision(ROOT),
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, batch=args.batch, samples=slots[0],
        input_tokens=[records[k][0] for k in slots[0]], groups=1, source_slot=0,
        methods=METHODS, output_tokens_per_request=128, warmup=4, formal64=False,
        timings_per_successful_arm=1, no_new_calibration=True,
        execution_environment=execution_environment(args.root)))
    write_json(args.output / "archive-per-group/catalog.json", dict(groups=[], errors=[]))
    command = [sys.executable, "-u", "-m", "scripts.probe_huginn_shared_prefix",
        "--root", str(args.root), "--output", str(args.output), "--gpu", str(args.gpu),
        "--expected-gpu-uuid", args.expected_gpu_uuid, "--worker"]
    with (args.output / "prefix.log").open("xb") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT)
        write_json(args.output / "status.json", dict(stage="actual_work", pid=child.pid,
                   controller_pid=os.getpid(), gpu_holders_started=0))
        rc = child.wait()
    status = "complete" if rc == 0 else "failed"
    if rc:
        lines = (args.output / "prefix.log").read_text(errors="replace").splitlines()
        signals = [s for line in lines if (s := memory_failure(line))]
        (args.output / "prefix").mkdir(exist_ok=True)
        progress = args.output / "prefix/progress.json"
        write_json(args.output / "prefix/failure.json", dict(returncode=rc,
            signal=signals[-1] if signals else None,
            stage=read_json(progress)["stage"] if progress.exists() else "startup"))
    archive_mode(args, "prefix", status)
    write_json(args.output / "status.json", dict(stage=status, formal64=False))


if __name__ == "__main__":
    main()
