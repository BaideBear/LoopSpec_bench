"""Resume an interrupted H800 cell on its original GPU without repeating saved arms.

Run this file outside the frozen checkout. The inference checkout and its source
binding stay unchanged; this CPU supervisor only appends --resume to the original
command after that GPU's original replica queue has ended.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def replica_finished(launch, state, job):
    replica = job["replica"]
    assigned = [item["key"] for item in launch["jobs"] if item["replica"] == replica]
    active = state.get("active", {})
    return (str(replica) not in active and replica not in active
            and all(key in state.get("completed", {}) for key in assigned))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--key", default="independent-b32")
    cli.add_argument("--deadline", default="2026-12-06T13:30:00+08:00")
    args = cli.parse_args()
    root = args.root.resolve()
    launch = json.loads((root / "launch.json").read_text())
    environment = json.loads((root / "execution-environment.json").read_text())
    if (sha256((root / "execution-environment.json").read_bytes()).hexdigest()
            != launch["execution_environment_sha256"]):
        raise ValueError("Recovery requires the original environment")
    repo = root / "repo"
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual != launch["code_commit"]:
        raise ValueError("Do not change the frozen inference source")
    job, = [item for item in launch["jobs"] if item["key"] == args.key]
    output = Path(job["output"])
    output.resolve().relative_to(root)
    if Path(__file__).resolve().is_relative_to(repo):
        raise ValueError("Run a copied supervisor outside the frozen source checkout")
    directory = root / "recovery" / args.key
    directory.mkdir(parents=True, exist_ok=False)
    os.environ.update(environment)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(repo))
    from bench.common import digest
    from bench.recurrent.forest_evaluation import unseal
    from scripts.archive_forest_groups import atomic_json
    from scripts.run_h800_panel import lease_pinned_gpu
    from scripts.run_shared_a800_cell import lease_directory, stage_failure

    deadline = datetime.fromisoformat(args.deadline)
    controller = json.loads((root / "execution-controller.json").read_text())
    record = dict(kind="h800-interrupted-cell-recovery", pid=os.getpid(),
                  driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  original_controller_pid=controller["pid"], execution_source=actual,
                  key=args.key, gpu_holders_started=0, max_actual_inference_gpus=2,
                  saved_arms_reused=True, timings_per_successful_arm=1)

    def status(stage, **extra):
        atomic_json(directory / "status.json", dict(record, stage=stage, **extra,
            updated=datetime.now(timezone.utc).isoformat()))

    status("waiting_for_original_replica")
    while True:
        state = json.loads((root / "status.json").read_text())
        if replica_finished(launch, state, job):
            break
        if datetime.now(timezone.utc) >= deadline:
            raise ValueError("Original replica did not finish before the recovery deadline")
        pid = controller["pid"]
        command = Path(f"/proc/{pid}/cmdline")
        if not command.exists() and state["stage"] not in ("complete", "complete_with_failures", "failed"):
            raise ValueError("Original controller is missing without a terminal observation")
        time.sleep(15)
    terminal = state["completed"][args.key]
    if output.joinpath("result.json.gz").exists():
        status("already_terminal", original_terminal=terminal)
        return
    if terminal["failure"] != dict(kind="process_signal", signal="SIGKILL"):
        raise ValueError("Only the observed interrupted SIGKILL cell is eligible")
    gpu = json.loads((root / "gpu-binding.json").read_text())["devices"][job["replica"]]
    if gpu["uuid"] != terminal["gpu_uuid"]:
        raise ValueError("Recovery must retain the same physical GPU")
    saved = {str(path.relative_to(output)): sha256(path.read_bytes()).hexdigest()
             for path in output.glob("slot-*/*.json.gz")}
    atomic_json(directory / "saved-before.json", saved)
    command = job["command"] + ["--worker", "--gpu", gpu["index"],
                               "--gpu-uuid", gpu["uuid"], "--resume"]
    atomic_json(directory / "launch.json", dict(record, command=command,
                original_terminal=terminal, gpu=gpu, saved_files=len(saved)))
    while True:
        if datetime.now(timezone.utc) >= deadline:
            raise ValueError("No idle original GPU before the recovery deadline")
        try:
            lease = lease_pinned_gpu(gpu)
            owned, fd = lease.__enter__()
            break
        except ValueError as error:
            if str(error) not in ("GPU must be idle at admission",
                                 "A cell runner already owns this physical GPU"):
                raise
            status("waiting_for_idle_original_gpu")
            time.sleep(10)
    try:
        with lease_directory(output.with_name(output.name + ".lease")):
            log = directory / "worker.log"
            with log.open("xb") as stream:
                worker = subprocess.Popen(command, cwd=repo,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=owned), stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, pass_fds=(fd,))
                status("actual_inference", worker_pid=worker.pid, gpu_uuid=owned)
                rc = worker.wait()
            if any(sha256((output / name).read_bytes()).hexdigest() != checksum
                   for name, checksum in saved.items()):
                raise ValueError("Recovery changed a previously saved successful arm/group")
            result = output / "result.json.gz"
            packet = unseal(result) if result.exists() else None
            if rc == 0:
                if (packet is None or packet["status"] != "ok"
                        or packet["code_commit"] != actual or packet["gpu_uuid"] != owned
                        or digest(packet["cell"]) != job["cell_sha256"]
                        or len(packet["cases"]) != job["groups"]):
                    raise ValueError("Recovered result differs from the frozen H800 binding")
            status("complete" if rc == 0 else "failed", returncode=rc, gpu_uuid=owned,
                   groups=len(list(output.glob("slot-*/complete.json.gz"))),
                   saved_files_unchanged=True, failure=stage_failure(log, 0, rc) if rc else None,
                   result_sha256=sha256(result.read_bytes()).hexdigest() if result.exists() else None)
    finally:
        lease.__exit__(None, None, None)


if __name__ == "__main__":
    main()
