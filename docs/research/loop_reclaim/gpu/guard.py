"""Run one bounded foreground experiment on an idle GPU. No wait list or holder."""

import csv
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def query(table, columns):
    args = ["nvidia-smi", f"--query-{table}={columns}", "--format=csv,noheader,nounits"]
    data = subprocess.check_output(args, text=True, timeout=5)
    return list(csv.reader(data.splitlines(), skipinitialspace=True))


def inspect(root, uuid, allowed_pid=None):
    devices = query("gpu", "uuid,memory.used,utilization.gpu")
    used, util = next((int(m), int(u)) for uid, m, u in devices if uid == uuid)
    if allowed_pid is None and (used > 32 or util != 0):
        raise RuntimeError("Not idle. Skipping.")
    for uid, pid in query("compute-apps", "gpu_uuid,pid"):
        if int(pid) == allowed_pid:
            continue
        if uid == uuid:
            raise RuntimeError("Another process on this device")
        proc = Path("/proc") / pid
        try:
            # The selected GPU is always exclusive. On *other* devices only
            # inspect processes running under the project account.
            if proc.stat().st_uid != os.getuid():
                continue
            cwd = str((proc / "cwd").resolve(strict=True))
            exe = str((proc / "exe").resolve(strict=True))
            if any(str(root) in p or "LoopSpec_bench" in p for p in (cwd, exe)):
                raise RuntimeError("Another LoopSpec job is active")
        except FileNotFoundError:
            continue
        except PermissionError:
            # Deal with processes exiting mid-query without ignoring a live conflict.
            if (uid, pid) in map(tuple, query("compute-apps", "gpu_uuid,pid")):
                raise RuntimeError("Cannot classify a live job under the project account")


def monitor(root, uid, job):
    try:
        inspect(root, uid, job.pid)
    except subprocess.TimeoutExpired:
        # Large pinned allocations may still be torn down as nvidia-smi
        # is polling. A live job must still fail closed on any timeout.
        if job.poll() is None:
            raise
        print("QUERY_TIMEOUT_AFTER_EXIT", job.returncode, file=sys.stderr, flush=True)
        # Preserve the child's actual exit status only after a fresh,
        # successful idle check. Never reuse a stale result for admission.
        # The utilization sample can include the last kernels after exit.
        # No child or CUDA context is kept alive during this interval.
        time.sleep(1.2)
        inspect(root, uid)


def main():
    root = Path(os.environ["LOOP_ROOT"]).resolve()
    index = int(sys.argv[1])
    seconds = int(sys.argv[2])
    if not 1 <= seconds <= 300:
        raise ValueError("expected a short experiment")
    uid = next(u for i, u in query("gpu", "index,uuid") if int(i) == index)
    locks = []
    for name in ["loop-reclaim-job.lock", f".loopspec-cell-{uid}.lock"]:
        f = (root / "gpu-locks" / name).open("a")
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(f)
    for _ in range(2):
        inspect(root, uid)
        time.sleep(0.3)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid)
    print("ADMITTED", index, seconds, flush=True)
    job = subprocess.Popen([sys.executable, "-Bu", *sys.argv[3:]], env=env, start_new_session=True)

    def interrupt(*_):
        raise KeyboardInterrupt

    for s in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(s, interrupt)
    until = time.monotonic() + seconds
    try:
        while job.poll() is None:
            if time.monotonic() >= until:
                raise TimeoutError("short experiment exceeded its budget")
            monitor(root, uid, job)
            try:
                job.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        return job.returncode
    finally:
        if job.poll() is None:
            os.killpg(job.pid, signal.SIGTERM)
            try:
                job.wait(timeout=4)
            except subprocess.TimeoutExpired:
                os.killpg(job.pid, signal.SIGKILL)
                job.wait()
        print("EXIT", index, job.returncode, flush=True)


if __name__ == "__main__":
    sys.exit(main())
