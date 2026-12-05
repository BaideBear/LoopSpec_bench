"""Run a finite original64 panel; preserve sealed successes and failure signals."""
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
import shutil

from bench.common import digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import CONFIG
from scripts.run_shared_a800_cell import stage_failure


def recompute_summary(packet, records, methods):
    # Sealed JSON restores case lists, while summarize requires hashable cases.
    slots = tuple(tuple(case) for case in packet["cell"]["samples"])
    return paired64.summarize(packet["cases"], slots, records, 128, methods,
        share_prompt_kv=False, require_witnesses=True)


def verify(packet, job, launch):
    assert packet["code_commit"] == launch["code_commit"]
    assert packet["gpu_uuid"] == launch["gpu_uuid"]
    assert packet["plan_sha256"] == launch["candidate_plan_sha256"]
    assert packet["original_frozen_sha256"] == launch["frozen_plan_sha256"]
    assert packet["runner_sha256"] == launch["runner_sha256"]
    assert digest(packet["cell"]) == job["cell_sha256"]
    assert len(packet["cases"]) == job["groups"] and not packet["interrupted_attempts"]
    assert (packet["tokens"], packet["context"], packet["seed"]) == (128, 2048, 20261125)
    assert set(packet["summary"]["methods"]) == set(launch["methods"])
    assert packet["canonical_free_slots"] and packet["timed_executions_per_successful_arm"] == 1
    assert packet["memory_configuration"]["requested_mem_fraction_static"] == .94
    assert packet["memory_configuration"]["common_to_all_arms"]
    assert packet["cell"]["execution_derivation"]["protected_min_active"] == 64
    records, _ = paired64.load_cases(read_json(CONFIG), Path("/root/gs/LoopSpec_runtime"),
        Path("/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json"),
        "huginn-3.5b", "independent", job["batch"])
    recomputed = recompute_summary(packet, records, launch["methods"])
    assert digest(recomputed) == digest(packet["summary"])
    for case in packet["cases"]:
        arms = case["arms"]
        counts = arms["forest"]["forest"]["stage_budget"]["counters"]
        assert (counts["enabled_steps"] > 0) == (job["batch"] == 64)
        if job["batch"] < 64:
            for name in ("recurrent_forwards", "loop_rows", "loop_steps", "physical_readout"):
                assert arms["forest"][name] == arms["forest_full"][name]
            for name in ("work", "generation", "suffix"):
                assert arms["forest"]["forest"][name] == arms["forest_full"]["forest"][name]
    accepted = all(m["matched_cases"] == job["groups"] for m in packet["summary"]["methods"].values())
    assert packet["status"] == ("ok" if accepted else "mismatch")
    return accepted


def main(directory, *, resume_verified=False):
    root = Path(directory)
    launch = read_json(root / "launch.json")
    policy_path = Path("/root/gs/cluster-policy.json")
    terminal = []
    if resume_verified:
        for name in ("status.json", "failure.txt", "worker.log", "terminal-backup.json"):
            path = root / name
            if path.exists():
                target = root / ("first-driver-" + name)
                if target.exists():
                    assert target.read_bytes() == path.read_bytes()
                else:
                    shutil.copyfile(path, target)

    def save(stage, **fields):
        (root / "status.json").write_text(json.dumps(dict(stage=stage, pid=os.getpid(),
            terminal=terminal, updated=datetime.now(timezone.utc).isoformat(),
            completed_groups=sum(r["groups"] for r in terminal),
            resumed_controller=resume_verified, **fields), indent=2) + "\n")

    def backup(phase):
        if resume_verified:
            phase = "verified-resume-" + phase
        archive = root / (phase + "-evidence.tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            for name in ("launch.json", "preflight.json", "cpu-validation.log", "closure.json",
                         "launcher.py", "driver.py", "status.json", "worker.log", "failure.txt",
                         "driver_verified_resume.py", "resume_after.py", "resume-worker.log", "handoff.json",
                         "first-driver-status.json", "first-driver-failure.txt",
                         "first-driver-terminal-backup.json", "resume-failure.txt"):
                if (root / name).is_file():
                    tar.add(root / name, arcname=name)
            tar.add(root / "repo/results/candidate-plan.json.gz", arcname="candidate-plan.json.gz")
            tar.add(root / "repo/results/protected64", arcname="receipts")
        raw = archive.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        url = launch["backup_prefix"] + root.name + "-" + phase + "-evidence.tar.gz"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(url, data=raw, method="PUT"), timeout=60):
            pass
        with opener.open(url, timeout=60) as response:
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
            policy.update(active_work_pid=os.getpid(), selection="Finite Huginn protected64 independent panel")
            policy_path.write_text(json.dumps(policy, indent=2) + "\n")
        save("prepared", planned_groups=64)
        backup("launch")
        for job in launch["jobs"]:
            out = Path(job["output"])
            result = out / "result.json.gz"
            reused = result.exists()
            if reused and not resume_verified or (out / "binding.json").exists() and not reused:
                raise ValueError("Keep existing evidence; do not repeat or implicitly resume")
            log = out.with_name(out.name + ".log")
            save("reuse_terminal" if reused else "actual_inference", key=job["key"], batch=job["batch"])
            if reused:
                returncode = 0
            else:
                with log.open("x") as stream:
                    process = subprocess.run(job["command"], cwd=root / "repo",
                        stdout=stream, stderr=subprocess.STDOUT)
                returncode = process.returncode
            packet = unseal(result) if result.exists() else None
            if packet is not None:
                binding = unseal(out / "binding.json")
                assert all(digest(packet[k]) == digest(v) for k, v in binding.items())
            accepted = verify(packet, job, launch) if packet is not None else False
            raw_files = sorted(out.parent.glob(out.name + ".attempt-*.terminal.json"))
            raw_terminal = read_json(raw_files[-1]) if raw_files else None
            failure = None if packet is not None else (
                raw_terminal["failure"] if raw_terminal else stage_failure(log, 0, returncode))
            if reused:
                assert raw_terminal is not None
                returncode = raw_terminal["returncode"]
            record = dict(key=job["key"], batch=job["batch"], returncode=returncode,
                accepted=accepted and returncode == 0, complete=packet is not None,
                reused_existing_terminal=reused,
                groups=len(packet["cases"]) if packet is not None else 0,
                partial_complete_groups=len(list(out.glob("slot-*/complete.json.gz"))),
                result_sha256=hashlib.sha256(result.read_bytes()).hexdigest() if result.exists() else None,
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                failure=failure, raw_terminal=raw_terminal)
            terminal_path = out.with_name(out.name + ".terminal.json")
            if terminal_path.exists():
                original = read_json(terminal_path)
                assert original["result_sha256"] == record["result_sha256"]
                assert original["accepted"] == record["accepted"]
                record = original
            else:
                terminal_path.write_text(json.dumps(record, indent=2) + "\n")
            terminal.append(record)
            save("cell_terminal", key=job["key"], batch=job["batch"])
            backup("cell-" + job["key"])
        save("complete" if all(r["accepted"] for r in terminal) else "complete_with_failures")
        backup("terminal")
    except BaseException:
        error = traceback.format_exc()
        (root / ("resume-failure.txt" if resume_verified else "failure.txt")).write_text(error)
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
    main(sys.argv[1], resume_verified="--resume-verified" in sys.argv[2:])
