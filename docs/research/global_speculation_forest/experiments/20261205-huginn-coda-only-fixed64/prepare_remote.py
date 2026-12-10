"""CPU prepare and durably seal the coda-only queue without changing active runs."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path("/root/gs/huginn-coda-only-fixed64")
FORMAL = Path("/root/gs/huginn-protected64-independent-88d3015")
PYTHON = "/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python"
STUDY = Path("docs/research/global_speculation_forest/experiments/20261205-huginn-coda-only-fixed64")


def main():
    inputs = json.loads((ROOT / "preparation-inputs.json").read_text())
    if (ROOT / "launch.json").exists() or (ROOT / "repo").exists():
        raise ValueError("Preserve existing preparation; no implicit restaging")
    if sha256((ROOT / "source.bundle").read_bytes()).hexdigest() != inputs["bundle_sha256"]:
        raise ValueError("Source transfer checksum differs")
    source = inputs["execution_source"]
    repo = ROOT / "repo"
    subprocess.run(["git", "clone", "--shared", "--no-checkout", str(FORMAL / "repo"), str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "fetch", str(ROOT / "source.bundle"), "HEAD"], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--detach", source], check=True)
    for name in ("loopspec", "copyloop"):
        target = repo / "third_party" / name
        target.rmdir()
        target.symlink_to("/root/gs/LoopSpec_runtime/third_party/" + name, target_is_directory=True)
    (repo / "results").mkdir(exist_ok=True)
    for name in ("candidate-plan.json.gz", "exact-input-closure.tar.gz"):
        shutil.copyfile(FORMAL / "repo/results" / name, repo / "results" / name)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(repo / "tests") + ":" + str(repo),
        LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat",
        XDG_CACHE_HOME="/root/gs/LoopSpec_runtime/cache")
    sys.path.insert(0, str(repo))
    from scripts.archive_forest_groups import archive_bytes, atomic_json, durable_upload, scan
    formal_launch = json.loads((FORMAL / "launch.json").read_text())
    jobs = []
    for role, batch, groups in [("diagnostic", 8, 1), *[("speed", b, q)
            for b, q in zip((64, 32, 16, 8, 4, 2, 1), (6, 9, 9, 10, 10, 10, 10), strict=True)]]:
        key = "target-audit" if role == "diagnostic" else f"coda-b{batch}"
        output = repo / "results" / key
        module = "scripts.audit_huginn_coda_target" if role == "diagnostic" else "scripts.run_huginn_coda_controls"
        command = [PYTHON, "-u", "-m", module, "--assets", "/root/gs/LoopSpec_runtime",
            "--cohort", "/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json",
            "--mixed64-plan", str(repo / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"),
            "--plan", str(repo / "results/candidate-plan.json.gz"),
            "--evidence", str(repo / "results/exact-input-closure.tar.gz"),
            "--huginn-backend-root", "/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec",
            "--batch", str(batch), "--gpu", "7", "--output",
            str(output / "slot-00") if role == "diagnostic" else str(output)]
        subprocess.run(command + ["--input-only"], cwd=repo, env=env, check=True)
        jobs.append(dict(key=key, role=role, batch=batch, groups=groups,
                         output=str(output), command=command))
    jobs.append(dict(key="failures", role="failure_evidence", batch=0, groups=0,
                     output=str(repo / "results/coda-failures")))
    subprocess.run([PYTHON, "-m", "unittest", "test_huginn_coda_controls", "-v"],
                   cwd=repo, env=env, check=True)
    atomic_json(ROOT / "closure.json", dict(kind="coda-only-closure-v1",
        source=source, original_frozen_sha256=formal_launch["frozen_plan_sha256"],
        candidate_plan_sha256=sha256((repo / "results/candidate-plan.json.gz").read_bytes()).hexdigest(),
        common_arena=True, same_card_sglang_ar=True, new_calibration=False,
        prerequisite_formal_root=str(FORMAL), after_native_root="/root/gs/huginn-mfh-native-qualifier-061b91d"))
    driver = repo / STUDY / "driver.py"
    launch = dict(kind="coda-only-original-fixed64-v1", code_commit=source,
        planned_speed_groups=64, planned_diagnostic_groups=1, timed_arms_per_speed_group=3,
        planned_timed_arms=192, jobs=jobs, gpu=7,
        gpu_uuid="GPU-58be08bf-a633-ff91-026d-3b66305e451e",
        frozen_plan_sha256=formal_launch["frozen_plan_sha256"], backup_prefix=formal_launch["backup_prefix"],
        driver_sha256=sha256(driver.read_bytes()).hexdigest(),
        created_at=datetime.now(timezone.utc).isoformat(), main_queue_changed=False)
    atomic_json(ROOT / "launch.json", launch)
    atomic_json(ROOT / "status.json", dict(stage="prepared", gpu_executions=0, speed_groups=0))
    scan(ROOT)
    files = [(str(path.relative_to(ROOT)), path.read_bytes())
             for path in [ROOT / "launch.json", ROOT / "closure.json", ROOT / "preparation-inputs.json",
                          ROOT / "source.bundle", driver, Path(__file__)]] + [
        (str(path.relative_to(ROOT)), path.read_bytes()) for path in (repo / "results").rglob("*.input.json")]
    raw = archive_bytes(files, dict(run=ROOT.name, role="cpu-preparation-and-source-no-weights"))
    url = launch["backup_prefix"] + ROOT.name + "-cpu-preparation.tar.gz"
    durable_upload(urllib.request.build_opener(urllib.request.ProxyHandler({})), url, raw)
    atomic_json(ROOT / "cpu-preparation-backup.json", dict(url=url, bytes=len(raw),
        sha256=sha256(raw).hexdigest(), readback_verified=True))
    with (ROOT / "archive-watcher.log").open("xb") as log:
        watcher = subprocess.Popen([PYTHON, str(repo / "scripts/archive_forest_groups.py"),
            str(ROOT), "--watch"], cwd=repo, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(1)
    if watcher.poll() is not None:
        raise ValueError("Archive watcher failed before GPU queue start; inspect archive-watcher.log")
    with (ROOT / "driver.log").open("xb") as log:
        worker = subprocess.Popen([PYTHON, str(driver)], cwd=repo, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(ROOT / "queue.json", dict(driver_pid=worker.pid, archive_watcher_pid=watcher.pid,
        gpu_executions_at_preparation=0, remote_root=str(ROOT), source=source))
    print(json.dumps(json.loads((ROOT / "queue.json").read_text())), flush=True)


if __name__ == "__main__":
    main()
