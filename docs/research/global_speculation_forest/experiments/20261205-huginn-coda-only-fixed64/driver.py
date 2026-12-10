"""Finite coda audit and fixed64 queue, after the existing formal/native jobs."""
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path("/root/gs/huginn-coda-only-fixed64")
FORMAL = Path("/root/gs/huginn-protected64-independent-88d3015")
NATIVE = Path("/root/gs/huginn-mfh-native-qualifier-061b91d")
POLICY = Path("/root/gs/cluster-policy.json")
GPU = "GPU-58be08bf-a633-ff91-026d-3b66305e451e"
DEADLINE = datetime.fromisoformat("2026-12-06T14:35:04+08:00")


def live(pid):
    if not isinstance(pid, int):
        return False
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().split(") ", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def prerequisite_reason(formal, native):
    if formal["stage"] not in ("complete", "complete_with_failures", "failed"):
        return "formal_panel_live"
    if formal["stage"] != "complete" or formal["completed_groups"] != 64:
        raise ValueError("Formal panel did not complete all64; no implicit recovery")
    if live(formal.get("pid")):
        return "formal_controller_exiting"
    if native["stage"] not in ("complete", "complete_with_failures", "failed"):
        return "native_qualification_live_or_waiting"
    if live(native.get("pid")):
        return "native_controller_exiting"
    return None


def main():
    sys.path.insert(0, str(ROOT / "repo"))
    from bench.common import digest, read_json
    from bench.recurrent.forest_evaluation import seal, unseal
    from scripts.archive_forest_groups import atomic_json
    from scripts.run_shared_a800_cell import stage_failure

    launch = read_json(ROOT / "launch.json")
    if (ROOT / "execution-started.json").exists():
        raise ValueError("An attempt exists; no implicit GPU repeats")
    terminals = []

    def status(stage, **fields):
        atomic_json(ROOT / "status.json", dict(stage=stage, pid=os.getpid(),
                    updated=datetime.now(timezone.utc).isoformat(), **fields))

    def archive_failure(key, error, log=None):
        out = ROOT / "repo/results/coda-failures"
        binding = dict(kind="coda-failure-evidence", code_commit=launch["code_commit"],
                       frozen_plan_sha256=launch["frozen_plan_sha256"])
        if not (out / "binding.json").exists():
            seal(out / "binding.json", binding)
        slot = out / ("slot-" + str(len(list(out.glob("slot-*")))).zfill(2))
        seal(slot / "failure.json.gz", dict(key=key, error=error, raw_log=log,
             terminals=terminals, speed_point=False))
        seal(slot / "complete.json.gz", dict(binding_sha256=digest(binding),
             row=dict(kind="failure-evidence-not-a-speed-group", key=key, failure=error)))

    try:
        last = None
        while True:
            if datetime.now(timezone.utc) >= DEADLINE:
                raise ValueError("Expiration reached before GPU lease")
            try:
                a, b = read_json(FORMAL / "status.json"), read_json(NATIVE / "status.json")
            except (OSError, ValueError):
                reason = "prerequisite_status_snapshot_transient"
            else:
                reason = prerequisite_reason(a, b)
            if reason is None:
                with Path("/root/gs/forest-policy.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    policy = read_json(POLICY)
                    if (policy["max_resident_gpus"] != 1 or policy["max_concurrent_gpus"] != 2
                            or policy["resident_gpu_index"] != 7 or GPU not in policy["allowed_gpu_uuids"]):
                        raise ValueError("Existing GPU policy differs")
                    if any(live(policy.get(k)) for k in ("active_work_pid", "temporary_pid", "temporary_work_pid")):
                        reason = "existing_owned_work_live"
                    else:
                        apps = subprocess.check_output(["nvidia-smi",
                            "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
                        if any(line.split(",")[0].strip() == GPU for line in apps.splitlines()):
                            reason = "gpu7_has_existing_process"
                        else:
                            policy.update(active_work_pid=os.getpid(),
                                          selection="Finite coda-only audit and original fixed64 ablation")
                            atomic_json(POLICY, policy)
                            break
            if reason != last:
                status("waiting", reason=reason, speed_groups=0, gpu_executions=0)
                print(json.dumps(dict(stage="waiting", reason=reason)), flush=True)
                last = reason
            time.sleep(5)

        atomic_json(ROOT / "execution-started.json", dict(pid=os.getpid(), source=launch["code_commit"]))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="7", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            XDG_CACHE_HOME="/root/gs/LoopSpec_runtime/cache", LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat",
            PATH="/root/gs/LoopSpec_runtime/.venvs/loopspec/bin:/usr/local/cuda/bin:" + os.environ["PATH"],
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            PYTHONPATH=str(ROOT / "repo/tests") + ":" + str(ROOT / "repo"))
        speed_groups = 0
        for job in launch["jobs"]:
            if "command" not in job:
                continue
            if datetime.now(timezone.utc) >= DEADLINE:
                raise ValueError("Expiration reached before next finite job")
            key = job["key"]
            log = ROOT / (key + ".log")
            with log.open("xb") as stream:
                worker = subprocess.Popen(job["command"], cwd=ROOT / "repo", env=env,
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                atomic_json(ROOT / "active-worker.json", dict(pid=worker.pid, key=key))
                status("actual_inference", key=key, worker_pid=worker.pid,
                       speed_groups=speed_groups, terminals=terminals)
                rc = worker.wait()
            raw = log.read_text()
            failure = stage_failure(log, 0, rc) if rc else None
            out = Path(job["output"])
            if job["role"] == "diagnostic":
                result_path = out / "slot-00/result.json.gz"
                result = unseal(result_path) if result_path.exists() else {}
                binding = dict(kind="coda-diagnostic-outer-binding", source=launch["code_commit"],
                    gpu_uuid=GPU, command=job["command"], frozen_plan_sha256=launch["frozen_plan_sha256"])
                seal(out / "binding.json", binding)
                seal(out / "slot-00/raw-log.json.gz", dict(raw_log=raw, failure=failure, returncode=rc))
                seal(out / "slot-00/complete.json.gz", dict(binding_sha256=digest(binding),
                    row=dict(kind="untimed-coda-target-audit-not-a-speed-group", result=result,
                             returncode=rc, failure=failure)))
                if rc or result.get("performance_gate") is not True:
                    archive_failure(key, failure or dict(kind="target_audit_gate_failed"), raw)
                    raise ValueError("Target audit gate failed; coda timing queue not started")
            else:
                completed = len(list(out.glob("slot-*/complete.json.gz")))
                speed_groups += completed
                if rc:
                    archive_failure(key, failure or dict(kind="cell_runtime_error"), raw)
            terminal = dict(key=key, role=job["role"], returncode=rc, failure=failure,
                completed_groups=len(list(out.glob("slot-*/complete.json.gz"))),
                log_sha256=sha256(log.read_bytes()).hexdigest())
            terminals.append(terminal)
            atomic_json(ROOT / (key + "-terminal.json"), terminal)
        status("complete" if speed_groups == 64 and all(t["returncode"] == 0 for t in terminals)
               else "complete_with_failures", speed_groups=speed_groups,
               diagnostic_groups=1, terminals=terminals)
    except BaseException:
        raw = traceback.format_exc()
        (ROOT / "driver-failure.txt").write_text(raw)
        archive_failure("driver", dict(kind="controller_error", traceback=raw))
        status("failed", speed_groups=locals().get("speed_groups", 0), raw_failure="driver-failure.txt",
               terminals=terminals)
        raise
    finally:
        with Path("/root/gs/forest-policy.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = read_json(POLICY)
            if policy.get("active_work_pid") == os.getpid():
                policy["active_work_pid"] = None
                atomic_json(POLICY, policy)


if __name__ == "__main__":
    main()
