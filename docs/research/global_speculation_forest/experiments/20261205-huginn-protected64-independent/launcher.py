"""Prepare one immutable 64-group Huginn panel; no weights are transferred."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace


def main(revision, bundle):
    if len(revision) != 40:
        raise ValueError("Full source revision required")
    root = Path("/root/gs/huginn-protected64-independent-" + revision[:7])
    root.mkdir()
    repo = root / "repo"
    subprocess.run(["git", "clone", "--no-checkout", bundle, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--detach", revision], check=True)
    for name in ("loopspec", "copyloop"):
        path = repo / "third_party" / name
        path.rmdir()
        path.symlink_to(Path("/root/gs/LoopSpec_runtime/third_party") / name)
    py = "/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python"
    env = dict(os.environ, PATH=str(Path(py).parent) + ":/usr/local/cuda/bin:" + os.environ["PATH"],
        LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat", XDG_CACHE_HOME="/root/gs/LoopSpec_runtime/cache",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(repo / "tests") + ":" + str(repo))
    with (root / "cpu-validation.log").open("x") as log:
        subprocess.run([py, "-m", "unittest", "test_huginn_protected_formal",
            "test_forest_path_budget", "test_forest_stage_budget", "test_forest_opportunity",
            "test_huginn_attribution_controls", "test_recurrent_benchmark", "test_forest_cost_closure",
            "test_forest_mixed_execution", "test_plan_forest_mixed64", "-q"],
            cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=log, stderr=subprocess.STDOUT, check=True)
    study = repo / "docs/research/global_speculation_forest/experiments"
    (repo / "results/protected64").mkdir(parents=True)
    plan = repo / "results/candidate-plan.json.gz"
    shutil.copyfile(study / "20261205-huginn-attribution-controls/candidate-plan.json.gz", plan)
    archive = repo / "results/exact-input-closure.tar.gz"
    subprocess.run([py, "-m", "scripts.close_forest_cost_archive",
        "--archive", str(repo / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"),
        "--recovered", str(study / "20261204-cost-dependencies/huginn-d8-b32-independent-calibration.json"),
        "--output", str(archive), "--receipt", str(repo / "results/closure.json")],
        cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
    shutil.copyfile(repo / "results/closure.json", root / "closure.json")
    sys.path.insert(0, str(repo))
    from bench.common import digest
    from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA
    from scripts.run_forest_mixed64 import protected_execution_cell, select_cell
    frozen = repo / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
    jobs, preflights = [], []
    for batch in (64, 32, 16, 8, 4, 2, 1):
        args = SimpleNamespace(plan=plan, assets=Path("/root/gs/LoopSpec_runtime"),
            cohort=Path("/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json"),
            mixed64_plan=frozen, evidence=archive, model="huginn-3.5b", draft=8,
            workload="independent", batch=batch, mem_fraction_static=.94)
        payload, original, records, slots, _, provenance = select_cell(args)
        cell = protected_execution_cell(original, 64)
        key = f"independent-b{batch}"
        out = repo / "results/protected64" / key
        command = [py, "-u", "-m", "scripts.run_forest_mixed64", "--assets", str(args.assets),
            "--cohort", str(args.cohort), "--mixed64-plan", str(frozen), "--plan", str(plan),
            "--evidence", str(archive), "--model", "huginn-3.5b", "--draft", "8",
            "--workload", "independent", "--batch", str(batch), "--gpu", "7",
            "--output", str(out), "--huginn-backend-root", "/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec",
            "--canonical-free-slots", "--mem-fraction-static", "0.94", "--protected-min-active", "64"]
        preflights.append(dict(key=key, batch=batch, groups=len(slots), slots_sha256=digest(slots),
            input_sha256=original["input_sha256"], original_cell_sha256=digest(original),
            execution_cell_sha256=digest(cell), cost_provenance=provenance,
            original_frozen_sha256=ORIGINAL_FROZEN_SHA, new_calibration=False))
        jobs.append(dict(key=key, batch=batch, groups=len(slots), cell_sha256=digest(cell),
            memory_fraction=.94, output=str(out), command=command))
    assert sum(j["groups"] for j in jobs) == 64
    launch = dict(code_commit=revision, model="huginn-3.5b", draft=8, workload="independent",
        gpu=7, gpu_uuid="GPU-58be08bf-a633-ff91-026d-3b66305e451e", planned_groups=64,
        timed_arms_per_group=12, planned_timed_arms=768, protected_min_active=64,
        methods=[*BASELINES, "forest_full", "forest"], new_calibration=False,
        candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
        evidence_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, jobs=jobs, created=datetime.now(timezone.utc).isoformat(),
        runner_sha256=hashlib.sha256((repo / "scripts/run_forest_mixed64.py").read_bytes()).hexdigest(),
        backup_prefix="http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/")
    (root / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    (root / "preflight.json").write_text(json.dumps(preflights, indent=2) + "\n")
    directory = study / "20261205-huginn-protected64-independent"
    shutil.copyfile(directory / "driver.py", root / "driver.py")
    shutil.copyfile(__file__, root / "launcher.py")
    with (root / "worker.log").open("x") as log:
        worker = subprocess.Popen([py, str(root / "driver.py"), str(root)], cwd=repo,
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (root / "worker.pid").write_text(str(worker.pid) + "\n")
    print(json.dumps(dict(root=str(root), pid=worker.pid, groups=64, timed_arms=768)))


if __name__ == "__main__":
    main(*sys.argv[1:])
