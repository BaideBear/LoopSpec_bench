"""Sequential short Nsight windows on frozen Huginn inputs; never formal timings."""
import argparse
from datetime import datetime, timezone
from fcntl import flock, LOCK_EX, LOCK_NB
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

from bench.common import ROOT, digest, git_revision, read_json, write_json
from bench.recurrent.benchmark import run_arm
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent import paired64
from bench.recurrent.nsys_window import summarize_sqlite, trace_decode_window
from bench.recurrent.pinned_metadata import set_pinned_metadata
from bench.recurrent.runtime import Request
from scripts.a800_failure import memory_failure
from scripts.archive_forest_groups import archive_bytes, atomic_json, durable_upload
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.probe_huginn_operator_modes import execution_environment, gpu_apps, load_executor, selected_inputs
from scripts.run_forest_mixed64 import configure_execution
from scripts.run_shared_a800_cell import GPU_LOCK_ROOT, lease_idle_gpu

ARMS = ("ar", "wavefront", "forest_full")


def child(args):
    parent, fd, inode, uuid = args.guard
    lease = GPU_LOCK_ROOT / f".loopspec-cell-{uuid}.lock"
    guard = Path(f"/proc/{parent}/fd/{fd}")
    if (not guard.exists() or guard.resolve() != lease.resolve()
            or guard.stat().st_ino != int(inode) or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid):
        raise ValueError("Nsight child lost its parent's exact GPU lease")
    with lease.open("a") as check:
        try:
            flock(check, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError("Nsight profiling GPU guard is not held")
    import torch
    if str(torch.cuda.get_device_properties(0).uuid) != uuid.removeprefix("GPU-"):
        raise ValueError("Profiler CUDA device differs from admitted GPU")
    out = args.output / args.child_arm
    write_json(out / "progress.json", dict(stage="model_load", pid=os.getpid(), gpu_uuid=uuid))
    plan, cell, records, slots, option = selected_inputs(args.root, 64)
    executor, backend_hash, options = load_executor(args.root, plan, cell, option, "deterministic")
    uploader = set_pinned_metadata(executor, args.pinned_metadata)
    spec = cell["arms"][args.child_arm]
    reference_root = ROOT / "results/huginn-operator-modes-b64-20261206-v4/deterministic/timing"
    reference_header = unseal(reference_root / "binding.json")
    if reference_header["cell"] != cell or reference_header["options"] != options:
        raise ValueError("Profiler changes the prior deterministic development configuration")
    header = dict(source=git_revision(ROOT), arm=args.child_arm, batch=64, gpu_uuid=uuid,
        backend_hash=backend_hash, options=options, cell=cell,
        reference_binding_sha256=digest(reference_header), pinned_metadata=args.pinned_metadata,
        execution_environment=execution_environment(args.root),
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, samples=slots[0], formal_timing=False)
    write_json(out / "setup.json", header)
    warm = [Request(f"warmup/{i}", records[key][0], 4) for i, key in enumerate(slots[0])]
    canonical_free_slot_placement(executor)
    runtime = configure_execution(executor, cell, spec)
    write_json(out / "progress.json", dict(stage="warmup", pid=os.getpid(), gpu_uuid=uuid))
    run_arm(runtime, warm, spec["implementation"], 8, target_depth=32,
            forest=spec.get("config"), trace_admissions=False)
    requests = [Request(paired64.request_id(0, key, i), records[key][0], 128)
                for i, key in enumerate(slots[0])]
    canonical_free_slot_placement(executor)
    runtime = configure_execution(executor, cell, spec)
    before = gpu_apps(uuid)
    write_json(out / "progress.json", dict(stage="profile", pid=os.getpid(), gpu_uuid=uuid))
    with trace_decode_window(executor, args.first, args.cores) as window:
        result, diagnostics = run_arm(runtime, requests, spec["implementation"], 8,
            target_depth=32, forest=spec.get("config"), trace_admissions=False)
    torch.cuda.synchronize()
    after = gpu_apps(uuid)
    sequences = [list(result.requests[r.request_id].tokens) for r in requests]
    if not window["complete"] or len(window["captured"]) != args.cores:
        raise ValueError("Generation did not cover the requested physical core window")
    reference = unseal(reference_root / f"slot-00/{args.child_arm}.json.gz")
    work = dict(loop_rows=sum(result.requests[r.request_id].loop_rows for r in requests),
                loop_steps=sum(result.requests[r.request_id].loop_steps for r in requests),
                recurrent_forwards=result.forwards)
    expected = {k: reference["timing"][k] for k in work}
    output = dict(window=window, sequences=sequences, output_sha256=[digest(s) for s in sequences],
        matches_prior_unprofiled_output=sequences == reference["sequences"],
        work=work, reference_work=expected, work_matches_prior=work == expected,
        max_forward_requests=result.max_forward_requests,
        external_gpu_pids_before=before, external_gpu_pids_after=after,
        pinned_metadata_uploads=uploader.snapshot() if uploader else None,
        diagnostics=diagnostics, not_for_speed_comparison=True)
    write_json(out / "execution.json.gz", output)
    if (not output["matches_prior_unprofiled_output"] or not output["work_matches_prior"]
            or result.max_forward_requests != 64):
        raise ValueError("Profiling changed the saved output, work or real batch coverage")
    set_pinned_metadata(executor, False)
    write_json(out / "progress.json", dict(stage="complete", gpu_uuid=uuid))


def archive(args, arm, status):
    root, directory = args.output, args.output / arm
    identity = dict(run=root.name, key=arm, slot="slot-00" if status == "complete"
        else "attempt-failed-00", batch=64, execution_source=git_revision(ROOT),
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA)
    # The report is enough to regenerate SQLite. Avoid storing both large copies.
    files = [(str(p.relative_to(root)), p.read_bytes()) for p in sorted(directory.rglob("*"))
             if p.is_file() and p.suffix not in (".sqlite", ".qdstrm")]
    files.append(("inputs.json", (root / "inputs.json").read_bytes()))
    full = archive_bytes(files, identity)
    endpoint = (args.root / "archive-endpoint-independent").read_text().strip().rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    checksum = sha256(full).hexdigest()
    name = f"profile-{arm}-raw-{checksum[:16]}.tar.gz"
    durable_upload(opener, endpoint + "/archives/" + name, full)
    raw_receipt = dict(archive=name, sha256=checksum, bytes=len(full), readback_verified=True,
        backup_prefix="ssh://gx@n32/home/gx/gs/loopspec-h800-evidence-20261206/archives/")
    small = archive_bytes([(p, raw) for p, raw in files if not p.endswith(".nsys-rep")]
        + [("raw-profile.json", (json.dumps(raw_receipt, indent=2) + "\n").encode())], identity)
    checksum = sha256(small).hexdigest()
    name = f"profile-{arm}-{checksum[:16]}.tar.gz"
    durable_upload(opener, endpoint + "/archives/" + name, small)
    target = root / "archive-per-group"
    (target / name).write_bytes(small)
    atomic_json(target / (arm + ".json"), dict(identity=identity, archive=name,
        sha256=checksum, bytes=len(small), readback_verified=True, status=status,
        raw_profile=raw_receipt))
    atomic_json(target / "catalog.json", dict(groups=[
        read_json(p) for p in target.glob("*.json") if p.stem not in
        ("catalog", "github-publication")], errors=[]))


def recover_ar(args):
    """CPU-only attestation of a valid capture rejected by tuple/list comparison."""
    source = args.output / "ar"
    directory = args.output / "ar-qualified"
    directory.mkdir()
    observed = read_json(source / "execution.json.gz")
    reference_root = ROOT / "results/huginn-operator-modes-b64-20261206-v4/deterministic/timing"
    reference = unseal(reference_root / "slot-00/ar.json.gz")
    setup = read_json(source / "setup.json")
    binding = unseal(reference_root / "binding.json")
    if (setup["cell"] != binding["cell"] or setup["options"] != binding["options"]
            or observed["sequences"] != reference["sequences"]
            or observed["output_sha256"] != [digest(s) for s in reference["sequences"]]
            or not observed["work_matches_prior"] or observed["max_forward_requests"] != 64
            or observed["work"] != {k: reference["timing"][k] for k in observed["work"]}
            or not observed["window"]["complete"]
            or len(observed["window"]["captured"]) != args.cores):
        raise ValueError("CPU recovery cannot establish matching output and work")
    with (directory / "export.log").open("xb") as log:
        subprocess.run([str(args.nsys), "export", "--type=sqlite", "--output",
            str(directory / "capture.sqlite"), str(source / "capture.nsys-rep")],
            check=True, stdout=log, stderr=subprocess.STDOUT)
    write_json(directory / "profile-summary.json",
               summarize_sqlite(directory / "capture.sqlite"))
    write_json(directory / "verification-correction.json", dict(
        source=git_revision(ROOT), role="CPU_only_requalification_no_inference_rerun",
        matches_prior_unprofiled_output=True, work_matches_prior=True,
        original_flag=observed["matches_prior_unprofiled_output"],
        explanation="Original current tokens were tuples, deserialized reference tokens lists; serialized token values and digests agree.",
        original_archive_receipt=read_json(args.output / "archive-per-group/ar.json"),
        source_files={p.name: sha256(p.read_bytes()).hexdigest() for p in
                      (source / "execution.json.gz", source / "setup.json", source / "capture.nsys-rep")},
        reference_output_sha256=[digest(s) for s in reference["sequences"]]))
    for name in ("setup.json", "execution.json.gz"):
        (directory / name).write_bytes((source / name).read_bytes())
    archive(args, "ar-qualified", "complete")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--nsys", type=Path, default=Path("/usr/local/cuda/bin/nsys"))
    cli.add_argument("--first", type=int, default=128)
    cli.add_argument("--cores", type=int, default=64)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    cli.add_argument("--recover-ar", action="store_true")
    cli.add_argument("--pinned-metadata", action="store_true")
    cli.add_argument("--child-arm", choices=ARMS)
    cli.add_argument("--guard", nargs=4)
    args = cli.parse_args()
    if ROOT != args.root.resolve() / "research/repo" or not args.output.resolve().is_relative_to(ROOT / "results"):
        raise ValueError("Keep profiling in the independent H800 research checkout")
    if args.recover_ar:
        if args.child_arm or args.guard:
            raise ValueError("CPU recovery cannot be a GPU child")
        return recover_ar(args)
    if args.child_arm:
        if not args.guard:
            raise ValueError("Profile child requires the parent's GPU lease")
        return child(args)
    if (args.output.exists() or args.guard or args.first < 0 or args.cores < 1
            or len(set(args.arms)) != len(args.arms)):
        raise ValueError("Choose a new result path and a nonempty capture")
    args.output.mkdir(parents=True)
    (args.output / "archive-per-group").mkdir()
    atomic_json(args.output / "archive-per-group/catalog.json", dict(groups=[], errors=[]))
    _, cell, records, slots, _ = selected_inputs(args.root, 64)
    write_json(args.output / "inputs.json", dict(source=git_revision(ROOT),
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, samples=slots[0],
        input_tokens=[records[k][0] for k in slots[0]], cell=cell, arms=args.arms,
        formal64=False, no_new_calibration=True, outputs_per_request=128,
        first_decode_core=args.first, captured_decode_cores=args.cores,
        pinned_metadata=args.pinned_metadata,
        execution_environment=execution_environment(args.root),
        nsys_version=subprocess.check_output([str(args.nsys), "--version"], text=True).strip()))
    pinned = None
    for arm in args.arms:
        directory = args.output / arm
        directory.mkdir()
        env = dict(os.environ, DISPLAY="")
        with lease_idle_gpu(args.gpu, wait_seconds=60) as (uuid, fd):
            if pinned and uuid != pinned:
                raise ValueError("Sequential profiles must use the same physical GPU")
            pinned = uuid
            env["CUDA_VISIBLE_DEVICES"] = uuid
            command = [str(args.nsys), "profile", "--trace=cuda,nvtx", "--sample=none",
                "--cpuctxsw=none", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                "--output", str(directory / "capture"), sys.executable, "-u", "-m",
                "scripts.profile_huginn_decode", "--root", str(args.root), "--output", str(args.output),
                "--gpu", str(args.gpu), "--first", str(args.first), "--cores", str(args.cores),
                "--child-arm", arm, "--guard", str(os.getpid()), str(fd),
                str(os.fstat(fd).st_ino), uuid]
            if args.pinned_metadata:
                command.append("--pinned-metadata")
            write_json(directory / "command.json", dict(command=command))
            with (directory / "nsys.log").open("xb") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT)
                write_json(args.output / "status.json", dict(stage="profiling", arm=arm,
                    nsys_pid=process.pid, controller_pid=os.getpid(), gpu_uuid=uuid))
                rc = process.wait()
        status = "complete"
        try:
            if rc:
                raise RuntimeError(f"Nsight/model process returncode {rc}")
            with (directory / "export.log").open("xb") as log:
                subprocess.run([str(args.nsys), "export", "--type=sqlite", "--output",
                    str(directory / "capture.sqlite"), str(directory / "capture.nsys-rep")],
                    check=True, stdout=log, stderr=subprocess.STDOUT)
            write_json(directory / "profile-summary.json",
                       summarize_sqlite(directory / "capture.sqlite"))
        except Exception as error:
            status = "failed"
            signals = [value for line in (directory / "nsys.log").read_text(errors="replace").splitlines()
                       if (value := memory_failure(line))]
            write_json(directory / "failure.json", dict(stage="profile_or_export",
                returncode=rc, error=f"{type(error).__name__}: {error}",
                signal=signals[-1] if signals else None))
        archive(args, arm, status)
        if status != "complete":
            write_json(args.output / "status.json", dict(stage="failed", arm=arm))
            return
    write_json(args.output / "status.json", dict(stage="complete", arms=args.arms,
        gpu_uuid=pinned, observed_at=datetime.now(timezone.utc).isoformat(), formal_timing=False))


if __name__ == "__main__":
    main()
