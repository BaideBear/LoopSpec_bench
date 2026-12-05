"""Resume CPU dispatch while retaining the original immutable inference checkout.

The old CPU controller must already be stopped; its GPU child is never signaled.
An unreaped child supplies its real Linux wait status before the old parent exits.
"""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from bench.common import ROOT, digest, git_revision, read_json
from bench.recurrent.forest_evaluation import unseal
from scripts.archive_forest_groups import atomic_json
from scripts.run_h800_fixed_main import archive_scan
from scripts.run_h800_panel import gpu_inventory, lease_pinned_gpu
from scripts.run_shared_a800_cell import lease_directory, stage_failure


def parse_proc_stat(raw):
    fields = raw[raw.rfind(")") + 2:].split()
    if len(fields) < 50:
        raise ValueError("Linux process stat lacks its wait-status field")
    return dict(state=fields[0], ppid=int(fields[1]), start_time=fields[19],
                wait_status=int(fields[49]), raw=raw)


def process(pid):
    return parse_proc_stat(Path(f"/proc/{pid}/stat").read_text())


def exit_code(record):
    if record["state"] != "Z":
        raise ValueError("A live process does not prove its exit status")
    status = record["wait_status"]
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return -os.WTERMSIG(status)
    raise ValueError("Process has no terminal wait status")


def next_admission(pending, inventory, hardware):
    """Choose the first runnable job, honoring a pinned job before generic work."""
    idle = [g for g in inventory if g["name"] == hardware
            and int(g["memory"]) <= 1 and int(g["utilization"]) == 0]
    for job in pending:
        for gpu in idle:
            if not job.get("required_gpu_uuid") or job["required_gpu_uuid"] == gpu["uuid"]:
                yield job, gpu


def terminal(study, job, rc, gpu, *, observation=None):
    out = Path(job["output"])
    log = study / "logs" / (job["key"] + ".log")
    result = dict(key=job["key"], returncode=rc, gpu_uuid=gpu,
        groups=len(list(out.glob("slot-*/complete.json.gz"))),
        blocked_methods=read_json(job["input"])["blocked_methods"],
        failure=stage_failure(log, 0, rc) if rc else None)
    if (out / "result.json.gz").exists():
        saved = unseal(out / "result.json.gz")
        if saved["gpu_uuid"] != gpu or digest(saved["cell"]) != job["cell_sha256"]:
            raise ValueError("Terminal source/device/configuration binding changed")
        result["status"] = saved["status"]
    if observation is not None:
        result["returncode_observation"] = observation
    path = study / "terminals" / (job["key"] + ".json")
    if path.exists():
        raise ValueError("Refusing to replace an existing terminal receipt")
    atomic_json(path, result)
    return result


def run(args):
    root, study, folder = args.root.resolve(), args.study.resolve(), args.handoff.resolve()
    launch = read_json(study / "launch.json")
    if ROOT != args.frozen_checkout.resolve() or git_revision(ROOT) != launch["code_commit"]:
        raise ValueError("Use PYTHONPATH and cwd from the original committed inference checkout")
    if subprocess.check_output(["git", "-C", str(ROOT), "diff", "HEAD", "--"], text=True).strip():
        raise ValueError("The original inference checkout must remain unchanged")
    pause = read_json(folder / "pause-receipt.json")
    old = pause["controller"]
    old_pid = old["pid"]
    observed = process(old_pid)
    if observed["start_time"] != old["start_time"] or observed["state"] not in ("T", "t"):
        raise ValueError("Original CPU controller was not stopped at the recorded identity")
    if Path(f"/proc/{old_pid}").stat().st_uid != os.getuid():
        raise ValueError("Refusing to manage another user's controller")
    before = read_json(study / "status.json")
    if before["pid"] != old_pid:
        raise ValueError("Another controller already took over")
    jobs = {j["key"]: j for j in launch["jobs"]}
    adopted = {a["worker_pid"]: a for a in before["active"].values() if "worker_pid" in a}
    witness = {r["pid"]: r for r in pause["workers_after"]}
    if set(adopted) != set(witness):
        raise ValueError("Live inference children differ from the paused handoff")
    for pid in adopted:
        record = process(pid)
        if record["ppid"] != old_pid or record["start_time"] != witness[pid]["start_time"]:
            raise ValueError("Adopted worker identity changed")
    completed = {}
    for key, value in before["completed"].items():
        saved = read_json(study / "terminals" / (key + ".json"))
        if saved != value:
            raise ValueError("Prior terminal receipt changed")
        completed[key] = saved
    pending = [j for j in launch["jobs"] if j["stage"] == "ready"
               and j["key"] not in completed
               and j["key"] not in {v["key"] for v in adopted.values()}]
    own, full_lease = {}, None
    state = dict(before, pid=os.getpid(), stage="draining_and_dispatching", active={},
        completed=completed, orchestration=dict(source_commit=args.source_commit,
            source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            original_inference_source=launch["code_commit"], old_cpu_controller_pid=old_pid,
            gpu_worker_signals_sent=[], handoff=str(folder)))
    deadline = datetime.now(timezone.utc) + timedelta(days=2)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + ":" + str(ROOT / "tests") + ":" + str(
        root / "runtime/local/huginn_backends/loopspec")

    def save():
        state["active"] = {
            "adopted-" + str(pid): dict(value, stage="inference")
            for pid, value in adopted.items()}
        state["active"].update({
            key: dict(key=key, stage="inference", gpu_uuid=v["gpu"],
                      worker_pid=v["process"].pid) for key, v in own.items()})
        state["waiting"] = [j["key"] for j in pending]
        state["updated"] = datetime.now(timezone.utc).isoformat()
        atomic_json(study / "status.json", state)

    def archive_health():
        health = read_json(folder / "archiver-health.json")
        if time.time() - health["time"] > 180 or "error_type" in health:
            raise RuntimeError("Independent CPU archiver needs attention")
        pid = health["pid"]
        process(pid)
        if str(folder / "archiver.py").encode() not in Path(f"/proc/{pid}/cmdline").read_bytes():
            raise ValueError("Independent archive watcher identity changed")

    with lease_directory(folder / "new-dispatcher.lease"):
        archive_health()
        save()
        try:
            while adopted or own or pending:
                for pid, value in list(adopted.items()):
                    record = process(pid)
                    if record["start_time"] != witness[pid]["start_time"] or record["ppid"] != old_pid:
                        raise ValueError("Drained worker identity changed")
                    if record["state"] != "Z":
                        continue
                    rc = exit_code(record)
                    proof = dict(pid=pid, **record, decoded_returncode=rc,
                        observation="unreaped child of the stopped original CPU controller")
                    proof_path = folder / (value["key"] + "-exit.json")
                    atomic_json(proof_path, proof)
                    state["completed"][value["key"]] = terminal(study, jobs[value["key"]], rc,
                        value["gpu_uuid"], observation=dict(path=str(proof_path), **proof))
                    del adopted[pid]
                if not adopted and full_lease is None:
                    observed = process(old_pid)
                    if observed["start_time"] != old["start_time"] or observed["state"] not in ("T", "t"):
                        raise ValueError("Stopped old CPU controller identity changed")
                    # All of its GPU children have naturally exited and their
                    # exact wait statuses are durable. Only the CPU parent exits.
                    os.kill(old_pid, signal.SIGKILL)
                    for _ in range(100):
                        try:
                            if process(old_pid)["state"] == "Z":
                                break
                        except FileNotFoundError:
                            break
                        time.sleep(.05)
                    full_lease = lease_directory(study / "controller.lease")
                    full_lease.__enter__()
                    state["stage"] = "running"
                    state["orchestration"]["old_cpu_controller_replaced_after_drain"] = True
                for key, child in list(own.items()):
                    rc = child["process"].poll()
                    if rc is None:
                        continue
                    state["completed"][key] = terminal(study, child["job"], rc, child["gpu"])
                    child["directory_lease"].__exit__(None, None, None)
                    child["gpu_lease"].__exit__(None, None, None)
                    del own[key]
                archive_health()
                if datetime.now(timezone.utc) >= deadline:
                    raise RuntimeError("Finite idle-GPU admission window expired")
                while len(adopted) + len(own) < 2 and pending:
                    admitted = None
                    for job, gpu in next_admission(pending, gpu_inventory(), launch["hardware"]):
                        context = lease_pinned_gpu(gpu)
                        try:
                            owned, fd = context.__enter__()
                        except ValueError as error:
                            if str(error) in ("GPU must be idle at admission",
                                              "A cell runner already owns this physical GPU"):
                                continue
                            raise
                        admitted = job, owned, fd, context
                        break
                    if admitted is None:
                        break
                    job, gpu, fd, context = admitted
                    directory_lease = lease_directory(Path(job["output"]).with_name(
                        Path(job["output"]).name + ".lease"))
                    try:
                        directory_lease.__enter__()
                        log = study / "logs" / (job["key"] + ".log")
                        command = [sys.executable, "-u", "-m", "scripts.run_h800_fixed_main",
                            "--root", str(root), "--study", str(study), "--mode", "worker",
                            "--key", job["key"], "--gpu-uuid", gpu]
                        with log.open("xb") as stream:
                            child = subprocess.Popen(command, cwd=ROOT,
                                env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, pass_fds=(fd,))
                    except BaseException:
                        directory_lease.__exit__(None, None, None)
                        context.__exit__(None, None, None)
                        raise
                    own[job["key"]] = dict(job=job, gpu=gpu, process=child,
                        gpu_lease=context, directory_lease=directory_lease)
                    pending.remove(job)
                    save()
                save()
                time.sleep(2)
            state["stage"] = "complete" if all(
                j["stage"] == "ready" and state["completed"][j["key"]]["returncode"] == 0
                and state["completed"][j["key"]].get("status") == "ok"
                and not state["completed"][j["key"]]["blocked_methods"]
                for j in launch["jobs"]) else "complete_with_failures"
            save()
            (folder / "archiver.stop").touch()
            time.sleep(6)
            archive_scan(root, study)
        except BaseException as error:
            state.update(stage="controller_failed", failure=dict(kind=type(error).__name__,
                         message=str(error)))
            save()
            raise
        finally:
            if full_lease is not None:
                full_lease.__exit__(None, None, None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "frozen-checkout", "handoff"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--source-commit", required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
