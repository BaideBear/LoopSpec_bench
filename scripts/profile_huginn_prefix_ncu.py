"""One baseline NCU diagnostic before generating any tensor-core prefix candidate."""
import argparse
import csv
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys

from bench.common import ROOT, git_revision, read_json, write_json
from scripts.probe_huginn_operator_modes import archive_mode, execution_environment
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--gpu", required=True, type=int)
    cli.add_argument("--hardware-gate", type=Path)
    cli.add_argument("--ncu", type=Path, default=Path("/usr/local/cuda/bin/ncu"))
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    args.batch = 64  # Archive namespace only; this is NOT a batch inference timing.
    if args.worker:
        from bench.recurrent.shared_prefix_witness import qualify_shared_prefix
        write_json(args.output / "ncu/qualification.json",
                   qualify_shared_prefix(dimensions=(96,), heads=55))
        return
    if (ROOT != args.root.resolve() / "research/repo"
            or not args.output.resolve().is_relative_to(ROOT / "results") or args.output.exists()):
        raise ValueError("Use a new diagnostic path in the H800 research checkout")
    args.output.mkdir(parents=True)
    out = args.output / "ncu"
    out.mkdir()
    write_json(args.output / "inputs.json", dict(source=git_revision(ROOT),
        diagnostic_only=True, formal64=False, inference_groups=0, kernel_timings=0,
        shape_note="Synthetic qualification, 11 queries and 55 heads, D96. Not a full B64 workload.",
        single_candidate_maximum=1, no_calibration_matrix=True,
        execution_environment=execution_environment(args.root)))
    write_json(args.output / "archive-per-group/catalog.json", dict(groups=[], errors=[]))
    status = "failed"
    with (args.output / "ncu.log").open("xb") as log:
        try:
            with lease_directory(args.output.with_name(args.output.name+".lease")), lease_idle_gpu(
                    args.gpu, wait_seconds=60) as (uuid, _):
                os.environ["CUDA_VISIBLE_DEVICES"] = uuid
                write_json(out / "setup.json", dict(source=git_revision(ROOT), gpu_uuid=uuid,
                    diagnostic_only=True, formal64=False, ncu=str(args.ncu)))
                os.environ["PATH"] = str(args.ncu.parent) + os.pathsep + os.environ["PATH"]
                hardware = subprocess.run([sys.executable, str(args.hardware_gate),
                    "--backend", "triton", "--out", str(out / "hardware.json"), "--attempts", "1"],
                    stdout=log, stderr=subprocess.STDOUT)
                if hardware.returncode or not read_json(out/"hardware.json")["generation_allowed"]:
                    raise RuntimeError("Hardware/tool gate rejected kernel generation")
                # One profiled baseline launch; internal NCU replay is diagnostic,
                # not repeated end-to-end benchmark timing or parameter selection.
                command = [str(args.ncu), "--set", "basic", "--kernel-name",
                    "regex:_shared_stage1", "--launch-count", "1", "--export", str(out/"baseline"),
                    sys.executable, "-u", "-m", "scripts.profile_huginn_prefix_ncu",
                    "--root", str(args.root), "--output", str(args.output),
                    "--gpu", str(args.gpu), "--worker"]
                write_json(out / "command.json", command)
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=180)
                if result.returncode:
                    raise RuntimeError(f"NCU capture returned {result.returncode}; no candidate generation")
                exported = subprocess.run([str(args.ncu), "--import",
                    str(out/"baseline.ncu-rep"), "--csv", "--page", "details"],
                    capture_output=True, text=True, timeout=30)
                (out/"metrics.csv").write_text(exported.stdout)
                (out/"import-stderr.txt").write_text(exported.stderr)
                metrics = []
                for row in csv.DictReader(StringIO(exported.stdout)):
                    name, value = row.get("Metric Name"), row.get("Metric Value")
                    if name and value:
                        metrics.append(dict(name=name, value=value, unit=row.get("Metric Unit")))
                if exported.returncode or not metrics:
                    raise RuntimeError("NCU report import lacks parsed metrics; no generation")
                write_json(out/"metrics.json", metrics)
                if not read_json(out/"qualification.json")["qualified"]:
                    raise RuntimeError("Baseline CUDA correctness qualification failed")
                status = "complete"
                write_json(out/"decision.json", dict(generation_allowed=True,
                    counters_captured=True, correctness_qualified=True,
                    limitations="Single synthetic diagnostic; no roofline near-peak or timing claim."))
        except BaseException as error:
            write_json(out/"stop.json", dict(generation_allowed=False, error=f"{type(error).__name__}: {error}",
                stage="baseline_hardware_correctness_or_ncu_gate", candidate_generated=False))
    archive_mode(args, "ncu", status)
    write_json(args.output/"status.json", dict(stage=status, formal64=False, inference_groups=0))


if __name__ == "__main__":
    main()
