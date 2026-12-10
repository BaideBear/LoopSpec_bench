"""Run a finite single-GPU direct-load queue; preserve every result/failure."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback
import urllib.request

from bench.common import digest, read_json
from bench.recurrent.forest_evaluation import unseal
from scripts.run_shared_a800_cell import stage_failure


def main(directory):
    root = Path(directory)
    launch = read_json(root / "launch.json")
    policy_path = Path("/root/gs/cluster-policy.json")
    terminal = []

    def save(stage, **fields):
        (root / "status.json").write_text(json.dumps(
            dict(stage=stage, pid=os.getpid(), terminal=terminal,
                 updated=datetime.now(timezone.utc).isoformat(), **fields), indent=2) + "\n")

    def backup(phase):
        archive = root / (phase + "-evidence.tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            for name in ("launch.json", "preflight.json", "cpu-validation.log", "candidate-selection.json",
                         "launcher.py", "driver.py", "status.json", "worker.log", "failure.txt", "closure.json"):
                if (root / name).is_file():
                    tar.add(root / name, arcname=name)
            tar.add(root / "repo/results/candidate-plan.json.gz", arcname="candidate-plan.json.gz")
            tar.add(root / "repo/results/direct-load", arcname="direct-load")
        raw = archive.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        url = launch["backup_prefix"] + root.name + "-" + phase + "-evidence.tar.gz"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(url, data=raw, method="PUT"), timeout=45):
            pass
        with opener.open(url, timeout=45) as response:
            back = hashlib.sha256(response.read()).hexdigest()
        assert checksum == back
        (root / (phase + "-backup.json")).write_text(json.dumps(
            dict(url=url, bytes=len(raw), sha256=checksum,
                 readback_sha256=back, readback_verified=True), indent=2) + "\n")

    try:
        with Path("/root/gs/forest-policy.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = read_json(policy_path)
            assert policy["max_concurrent_gpus"] == 2 and policy["max_resident_gpus"] == 1
            assert policy["resident_gpu_index"] == launch["gpu"] == 7
            assert launch["gpu_uuid"] in policy["allowed_gpu_uuids"]
            for key in ("active_work_pid", "temporary_pid", "temporary_work_pid"):
                pid = policy.get(key)
                if pid and (Path("/proc") / str(pid) / "cmdline").exists():
                    raise ValueError("Another recorded work process is live")
            policy.update(active_work_pid=os.getpid(), selection="Finite Huginn direct-load, two groups / ten direct-selector load controls")
            policy_path.write_text(json.dumps(policy, indent=2) + "\n")
        save("prepared", formal_groups=0)
        backup("launch")
        for job in launch["jobs"]:
            out = Path(job["output"])
            result = out / "result.json.gz"
            if result.exists():
                raise ValueError("Do not re-time existing terminal evidence")
            log = out.with_name(out.name + ".log")
            save("actual_inference", key=job["key"])
            with log.open("x") as stream:
                process = subprocess.run(job["command"], cwd=root / "repo",
                                         stdout=stream, stderr=subprocess.STDOUT)
            packet = unseal(result) if result.exists() else None
            accepted = False
            if packet is not None:
                binding = unseal(out / "binding.json")
                assert all(digest(packet[k]) == digest(v) for k, v in binding.items())
                expected = read_json(job["preflight"])
                assert hashlib.sha256(Path(job["preflight"]).read_bytes()).hexdigest() == job["preflight_sha256"]
                assert all(digest(packet[k]) == digest(v) for k, v in expected.items() if k != "gpu_measurements")
                assert packet["code_commit"] == launch["code_commit"] and packet["gpu_uuid"] == launch["gpu_uuid"]
                assert len(packet["summary"]["methods"]) == 4 and len(packet["cases"]) == 1
                assert not packet["interrupted_attempts"]
                accepted = process.returncode == 0 and packet["status"] == "ok" and all(
                    m["matched_cases"] == 1 for m in packet["summary"]["methods"].values())
            record = dict(key=job["key"], batch=job["batch"], workload=job["workload"],
                          returncode=process.returncode, accepted=accepted, complete=result.exists(),
                          failure=None if packet is not None else stage_failure(log, 0, process.returncode),
                          result_sha256=hashlib.sha256(result.read_bytes()).hexdigest() if result.exists() else None,
                          log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
            out.with_name(out.name + ".terminal.json").write_text(json.dumps(record, indent=2) + "\n")
            terminal.append(record)
            save("cell_terminal", key=job["key"])
            backup("cell-" + job["key"])
        save("complete" if all(r["accepted"] for r in terminal) else "complete_with_failures",
             formal_groups=0, development_groups=2, planned_timed_arms=10)
        backup("terminal")
    except BaseException:
        error = traceback.format_exc()
        (root / "failure.txt").write_text(error)
        save("failed", exception=error)
        try:
            backup("terminal")
        except Exception:
            traceback.print_exc()
        raise
    finally:
        with Path("/root/gs/forest-policy.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = read_json(policy_path)
            if policy.get("active_work_pid") == os.getpid():
                policy["active_work_pid"] = None
            policy_path.write_text(json.dumps(policy, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
