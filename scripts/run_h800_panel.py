"""Finite two-replica H800 panel; wait on CPU, never reserve or burn a GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import traceback

from bench.common import ROOT, digest, read_json
from bench.recurrent.forest_evaluation import unseal
from scripts.archive_forest_groups import atomic_json
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, stage_failure


def gpu_inventory():
    raw = subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,name,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    return [dict(zip(("index", "name", "uuid", "memory", "utilization"),
                     (part.strip() for part in line.split(",")), strict=True))
            for line in raw.splitlines()]


@contextmanager
def lease_pinned_gpu(gpu):
    # The shared admission API takes an index, then verifies the physical UUID.
    with lease_idle_gpu(int(gpu["index"]), wait_seconds=5) as owned:
        if owned[0] != gpu["uuid"]:
            raise ValueError("Pinned H800 identity changed before admission")
        yield owned


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    if ROOT != root / "repo" or (root / "execution-controller.json").exists():
        raise ValueError("Preserve any existing controller attempt")
    launch = read_json(root / "launch.json")
    atomic_json(root / "execution-controller.json", dict(pid=os.getpid(),
        started=datetime.now(timezone.utc).isoformat(), source=launch["code_commit"]))
    deadline = datetime.fromisoformat("2026-12-06T13:30:00+08:00")
    guard = threading.Lock()
    active, completed, failures = {}, {}, []
    devices = None

    def status(stage="running"):
        with guard:
            atomic_json(root / "status.json", dict(stage=stage, pid=os.getpid(),
                updated=datetime.now(timezone.utc).isoformat(), active=dict(active),
                completed=dict(completed), failures=list(failures),
                completed_groups=sum(v["groups"] for v in completed.values()),
                gpu_holders_started=0, gpu_allocated_while_waiting=False,
                pinned_devices=devices, max_actual_inference_gpus=2))

    # Choose only physically idle H800s. Merely low utilization with a resident
    # foreign Ray/CUDA process is not admission. No CUDA context is created here.
    while devices is None:
        if datetime.now(timezone.utc) >= deadline:
            raise ValueError("No two idle H800s before the finite admission deadline")
        inventory = gpu_inventory()
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
            "--format=csv,noheader"], text=True).splitlines()
        busy = {value.strip() for value in apps}
        free = [g for g in inventory if g["name"] == launch["hardware"]
                and int(g["memory"]) in (0, 1) and int(g["utilization"]) == 0 and g["uuid"] not in busy]
        if len(free) >= 2:
            devices = free[:2]
            atomic_json(root / "gpu-binding.json", dict(devices=devices, inventory=inventory,
                observed=datetime.now(timezone.utc).isoformat(), holders_started=0))
            break
        status("waiting_for_two_idle_h800s")
        time.sleep(5)

    def replica(index):
        gpu = devices[index]
        for job in (j for j in launch["jobs"] if j["replica"] == index):
            key, out = job["key"], Path(job["output"])
            while True:
                if datetime.now(timezone.utc) >= deadline:
                    raise ValueError("Admission deadline before " + key)
                # Admission failures cannot become false timing/OOM results.
                # This loop never imports Torch or keeps a GPU allocation.
                try:
                    lease = lease_pinned_gpu(gpu)
                    owned, fd = lease.__enter__()
                except ValueError as error:
                    if str(error) not in ("GPU must be idle at admission",
                                          "A cell runner already owns this physical GPU"):
                        raise
                    with guard:
                        active[index] = dict(key=key, stage="waiting_for_idle_gpu", gpu=gpu["uuid"])
                    status()
                    continue
                break
            try:
                with lease_directory(out.with_name(out.name + ".lease")):
                    with guard:
                        active[index] = dict(key=key, stage="actual_inference", gpu=owned)
                    status()
                    command = [*job["command"], "--gpu", gpu["index"], "--worker", "--gpu-uuid", owned]
                    log = root / (key + ".log")
                    with log.open("xb") as stream:
                        worker = subprocess.Popen(command, cwd=ROOT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=owned),
                            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(fd,))
                        with guard:
                            active[index]["worker_pid"] = worker.pid
                        status()
                        rc = worker.wait()
                    paths = sorted(out.glob("slot-*/complete.json.gz"))
                    terminal = dict(key=key, batch=job["batch"], replica=index, gpu_uuid=owned,
                        returncode=rc, groups=len(paths),
                        failure=stage_failure(log, 0, rc) if rc else None)
                    if rc == 0:
                        packet = unseal(out / "result.json.gz")
                        if (packet["gpu_uuid"] != owned or digest(packet["cell"]) != job["cell_sha256"]
                                or len(paths) != job["groups"] or packet["code_commit"] != launch["code_commit"]):
                            raise ValueError("Result differs from the frozen H800 binding")
                        terminal["status"] = packet["status"]
                    atomic_json(root / (key + "-terminal.json"), terminal)
                    with guard:
                        completed[key] = terminal
                        active.pop(index, None)
                    status()
            finally:
                lease.__exit__(None, None, None)

    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(replica, (0, 1)))
        status("complete" if sum(v["groups"] for v in completed.values()) == 64
               and all(v["returncode"] == 0 for v in completed.values()) else "complete_with_failures")
    except BaseException:
        with guard:
            failures.append(dict(kind="controller_error", traceback=traceback.format_exc()))
        status("failed")
        raise


if __name__ == "__main__":
    main()
