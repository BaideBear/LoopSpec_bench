"""Wait for the formal panel, lease GPU7, run native B1 once, seal all outcomes."""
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

ROOT = Path("/root/gs/huginn-mfh-native-qualifier-061b91d")
FORMAL = Path("/root/gs/huginn-protected64-independent-88d3015")
POLICY = Path("/root/gs/cluster-policy.json")
GPU = "GPU-58be08bf-a633-ff91-026d-3b66305e451e"
DEADLINE = datetime.fromisoformat("2026-12-06T14:35:04+08:00")


def formal_wait_reason(state, *, controller_live):
    if state["stage"] not in ("complete", "complete_with_failures", "failed"):
        return "formal_panel_live"
    if state["stage"] != "complete" or state["completed_groups"] != 64:
        raise ValueError("Formal panel is terminal but not all 64 groups passed")
    return "formal_controller_still_exiting" if controller_live else None


def live(pid):
    if not isinstance(pid, int):
        return False
    try:
        state = (Path("/proc") / str(pid) / "stat").read_text().split(") ", 1)[1].split()[0]
        return state != "Z"
    except FileNotFoundError:
        return False


def main():
    sys.path.insert(0, str(ROOT / "repo"))
    from bench.common import digest, read_json
    from bench.recurrent.forest_evaluation import seal, unseal
    from scripts.archive_forest_groups import atomic_json
    from scripts.run_shared_a800_cell import stage_failure

    launch = read_json(ROOT / "launch.json")
    if (ROOT / "native-worker.pid").exists():
        raise ValueError("A native attempt exists; no implicit repeat or recovery")
    if read_json(ROOT / "preparation.json")["status"] != "cpu_ready":
        raise ValueError("Finish the recorded CPU qualification first")
    out = Path(launch["jobs"][0]["output"])
    slot = out / "slot-00"
    last_reason = None

    def status(stage, **fields):
        atomic_json(ROOT / "status.json", dict(stage=stage, pid=os.getpid(),
                    updated=datetime.now(timezone.utc).isoformat(), **fields))

    def wait_reason():
        try:
            state = read_json(FORMAL / "status.json")
        except (OSError, ValueError):
            # The original controller writes its status in place. A partial
            # observation is not a terminal failure or permission to restart it.
            return "formal_status_snapshot_transient"
        return formal_wait_reason(state, controller_live=live(state.get("pid")))

    try:
        while True:
            if datetime.now(timezone.utc) >= DEADLINE:
                raise ValueError("Cluster expiration reached; refusing a new GPU attempt")
            reason = wait_reason()
            if reason is None:
                with Path("/root/gs/forest-policy.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    policy = read_json(POLICY)
                    if (policy["max_resident_gpus"] != 1 or policy["max_concurrent_gpus"] != 2
                            or policy["resident_gpu_index"] != 7 or GPU not in policy["allowed_gpu_uuids"]):
                        raise ValueError("Existing GPU policy differs")
                    if any(live(policy.get(k)) for k in
                           ("active_work_pid", "temporary_pid", "temporary_work_pid")):
                        reason = "existing_owned_work_still_live"
                    else:
                        apps = subprocess.check_output(["nvidia-smi",
                            "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
                        if any(line.split(",")[0].strip() == GPU for line in apps.splitlines()):
                            reason = "gpu7_has_an_existing_process"
                        else:
                            policy.update(active_work_pid=os.getpid(),
                                          selection="Finite native MFH B1 external qualification")
                            atomic_json(POLICY, policy)
                            break
            if reason != last_reason:
                status("waiting", reason=reason, gpu_executions=0)
                print(json.dumps(dict(stage="waiting", reason=reason)), flush=True)
                last_reason = reason
            time.sleep(5)

        reference = unseal(FORMAL / "repo/results/protected64/independent-b1/binding.json")
        prepared = unseal(ROOT / "repo/results/mfh-native/input-only.json.gz")
        binding = dict(kind="mfh-native-outer-single-qualification-v1",
                       execution_source=launch["code_commit"], gpu_uuid=GPU,
                       frozen_plan_sha256=launch["frozen_plan_sha256"],
                       input_preflight_sha256=digest(prepared),
                       formal_b1_binding_sha256=digest(reference),
                       command=launch["command"], driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                       external_qualification=True, shared_batch_port=False,
                       timings_per_arm=1, existing_ar_reused=True)
        seal(out / "binding.json", binding)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="7", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", XDG_CACHE_HOME="/root/gs/LoopSpec_runtime/cache",
                   LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat",
                   PATH="/root/gs/LoopSpec_runtime/.venvs/loopspec/bin:/usr/local/cuda/bin:" + os.environ["PATH"],
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        env["PYTHONPATH"] = str(ROOT / "repo/tests") + ":" + str(ROOT / "repo")
        # Input-only preparation ran in a separate process; there are no inherited
        # LOOPAHEAD profile values to override the author's environment defaults.
        for key in list(env):
            if key.startswith("LOOPAHEAD_"):
                del env[key]
        with (ROOT / "native.log").open("xb") as log:
            worker = subprocess.Popen(launch["command"], cwd=ROOT / "repo", env=env,
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            (ROOT / "native-worker.pid").write_text(str(worker.pid) + "\n")
            status("actual_inference", gpu_executions=1, worker_pid=worker.pid)
            returncode = worker.wait()
        log_text = (ROOT / "native.log").read_text()
        result_path = slot / "result.json.gz"
        result = unseal(result_path) if result_path.exists() else None
        failure = stage_failure(ROOT / "native.log", 0, returncode) if returncode else None
        terminal = dict(returncode=returncode, result_status=(result or {}).get("status"),
                        failure=failure, log_sha256=sha256((ROOT / "native.log").read_bytes()).hexdigest(),
                        result_sha256=sha256(result_path.read_bytes()).hexdigest() if result_path.exists() else None,
                        gpu_uuid=GPU, external_qualification=True, shared_batch_port=False)
        atomic_json(slot / "native-terminal.json", terminal)
        # Immutable log is bundled with raw initialization/graph/OOM signals.
        (slot / "native-log.json").write_text(json.dumps(dict(raw_log=log_text)) + "\n")
        seal(slot / "complete.json.gz", dict(binding_sha256=digest(binding),
             row=dict(kind="native-qualification-terminal", **terminal)))
        status("complete" if returncode == 0 else "complete_with_failures",
               completed_groups=1, gpu_executions=1, terminal=terminal)
        print(json.dumps(terminal), flush=True)
    except BaseException:
        (ROOT / "driver-failure.txt").write_text(traceback.format_exc())
        status("failed", raw_failure="driver-failure.txt")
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
