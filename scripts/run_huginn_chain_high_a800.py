"""Serial high-batch frozen-quota followup; carry completed B64 slot00."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from bench.common import ROOT, git_revision, read_json, write_json
from bench.recurrent.matrix import sha256_file
from scripts.archive_forest_groups import atomic_json
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_huginn_credit_a800 import DEADLINE


def adopt(root, source):
    """Publish the already independently backed up immutable packet, once."""
    receipt = read_json(source)
    if (not receipt["readback_verified"] or not receipt["independent_backup"]
            or receipt["status"] != "complete"):
        raise ValueError("Carry only completed independently backed up results")
    target = root/"archive-per-group"
    filename = receipt["archive"]
    raw = (source.parent/filename).read_bytes()
    from scripts.publish_forest_groups import validate_archive
    validate_archive(raw, receipt)
    archive = target/filename
    if archive.exists() and archive.read_bytes() != raw:
        raise ValueError("Archive collision")
    archive.write_bytes(raw)
    name = receipt["identity"]["key"]+"-"+receipt["identity"]["slot"]+".json"
    if (target/name).exists():
        raise ValueError("Never carry the same completed arm twice")
    atomic_json(target/name, receipt)
    atomic_json(target/"catalog.json", dict(groups=[read_json(p) for p in
        sorted(target.glob("*.json")) if p.stem not in ("catalog", "github-publication")], errors=[]))
    return dict(receipt=name, sha256=receipt["sha256"], identity=receipt["identity"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--source-run", type=Path, required=True)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--continue-from", type=Path)
    args = cli.parse_args()
    if (args.output.exists() or not args.output.resolve().is_relative_to(ROOT/"results")
            or datetime.now(timezone.utc) >= DEADLINE):
        raise ValueError("Use a new serial output before the backup margin")
    source = read_json(args.source_run/"launch.json")
    job, = [job for job in source["jobs"] if job["batch"] == 64]
    command = job["command"]
    frozen = Path(command[command.index("--mixed64-plan")+1])
    if sha256_file(frozen) != ORIGINAL_FROZEN_SHA:
        raise ValueError("Do not replace the original 64-inference allocation")
    quota = {int(batch):len(slots) for batch, slots in
             read_json(frozen)["models"]["huginn-3.5b"]["independent"].items()}
    if sum(quota.values()) != 64:
        raise ValueError("Original allocation no longer totals 64 executions")
    args.output.mkdir(parents=True)
    (args.output/"archive-per-group").mkdir()
    atomic_json(args.output/"archive-per-group/catalog.json", dict(groups=[], errors=[]))
    carry_paths = list((
        ROOT/"results/controls-b64-v1/archive-per-group/forest_full.json",
        ROOT/"results/shared-b64-v1/archive-per-group/huginn_shared_chain.json"))
    if args.continue_from is not None:
        status = read_json(args.continue_from/"status.json")
        if status["stage"] != "child_failed":
            raise ValueError("Only continue an explicitly terminal failed queue")
        failed = status["job"]
        failed_directory = args.continue_from/f"b{failed['batch']}-slot-{failed['slot']:02d}"
        if list(failed_directory.rglob("attempt.json")):
            raise ValueError("Do not automatically repeat a group that entered timing")
        carry_paths += [path for path in (args.continue_from/"archive-per-group").glob("*.json")
                        if path.stem not in ("catalog", "github-publication")
                        and read_json(path)["status"] == "complete"]
    carried, covered = [], {}
    for path in carry_paths:
        receipt = read_json(path)
        identity = receipt["identity"]
        key = identity["batch"], identity["slot"], identity["key"]
        if key in covered:
            if covered[key] != receipt["sha256"]:
                raise ValueError("Ambiguous carried measurement")
            continue
        covered[key] = receipt["sha256"]
        carried.append(adopt(args.output, path))
    jobs = [dict(batch=batch, slot=slot,
                 methods=[method for method in ("forest_full", "huginn_shared_chain")
                          if (batch, f"slot-{slot:02d}", f"a800-b{batch}-{method}") not in covered])
            for batch in (64, 32, 16) for slot in range(quota[batch])]
    jobs = [job for job in jobs if job["methods"]]
    write_json(args.output/"declaration.json", dict(
        kind="huginn-chain-high-original-quota-v1", source=git_revision(ROOT),
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, original_all_batch_quotas=quota,
        new_jobs=jobs, carried=carried, methods=["forest_full", "huginn_shared_chain"],
        method_order="reference then candidate within each new group",
        warmup_tokens=4, output_tokens=128, timings_per_new_arm=1,
        no_new_ar=True, no_new_calibration=True, no_holders=True,
        shared_coda_separate_factor=True, start_new_arm_before=DEADLINE.isoformat(),
        continuation_source=str(args.continue_from) if args.continue_from else None,
        note="High-batch subset of original64, not 64 groups per batch or completed all-tier SOTA"))
    completed = []
    for job in jobs:
        if datetime.now(timezone.utc) >= DEADLINE:
            write_json(args.output/"status.json", dict(stage="deadline_stop", completed=completed,
                remaining=jobs[len(completed):]))
            return
        child_output = args.output/f"b{job['batch']}-slot-{job['slot']:02d}"
        command = [sys.executable, "-u", "-m", "scripts.probe_huginn_credit_a800",
            "--source-run", str(args.source_run), "--output", str(child_output),
            "--assets", str(args.assets), "--batch", str(job["batch"]),
            "--source-slot", str(job["slot"]), "--gpu", str(args.gpu),
            "--publish-root", str(args.output), "--wait-gpu-seconds", "60",
            "--methods", *job["methods"]]
        write_json(args.output/"status.json", dict(stage="running", job=job, command=command,
            completed=completed))
        process = subprocess.Popen(command, cwd=ROOT)
        write_json(args.output/"child.json", dict(pid=process.pid, job=job, command=command))
        code = process.wait()
        if code:
            write_json(args.output/"status.json", dict(stage="child_failed", job=job,
                returncode=code, completed=completed, remaining=jobs[len(completed)+1:]))
            raise SystemExit(code)
        completed.append(job)
    write_json(args.output/"status.json", dict(stage="complete", completed=completed, remaining=[]))


if __name__ == "__main__":
    main()
