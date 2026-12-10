"""Launch the two-group, ten-arm execution-budget development screen."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main(revision, bundle):
    if len(revision) != 40:
        raise ValueError("Full source revision required")
    root = Path("/root/gs/forest-huginn-direct-load-" + revision[:7])
    root.mkdir()
    repo = root / "repo"
    subprocess.run(["git", "clone", "--no-checkout", bundle, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--detach", revision], check=True)
    assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == revision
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
        subprocess.run([py, "-m", "unittest", "test_forest_path_budget", "test_forest_stage_budget", "test_forest_opportunity",
                        "test_huginn_attribution_controls", "test_recurrent_benchmark",
                        "test_forest_cost_closure", "-q"], cwd=repo,
                       env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=log, stderr=subprocess.STDOUT, check=True)
    study = repo / "docs/research/global_speculation_forest/experiments"
    (repo / "results/direct-load").mkdir(parents=True)
    plan = repo / "results/candidate-plan.json.gz"
    shutil.copyfile(study / "20261205-huginn-attribution-controls/candidate-plan.json.gz", plan)
    frozen = repo / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
    archive = repo / "results/exact-input-closure.tar.gz"
    recovered = study / "20261204-cost-dependencies/huginn-d8-b32-independent-calibration.json"
    subprocess.run([py, "-m", "scripts.close_forest_cost_archive",
        "--archive", str(repo / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"),
        "--recovered", str(recovered), "--output", str(archive),
        "--receipt", str(repo / "results/closure.json")], cwd=repo,
        env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
    shutil.copyfile(repo / "results/closure.json", root / "closure.json")
    jobs, records = [], []
    for batch in (16, 32):
        key = f"independent-b{batch}"
        out = repo / "results/direct-load" / key
        command = [py, "-u", "-m", "scripts.run_huginn_stage_budget_controls",
                   "--assets", "/root/gs/LoopSpec_runtime", "--cohort",
                   "/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json",
                   "--mixed64-plan", str(frozen), "--plan", str(plan), "--evidence",
                   str(archive),
                   "--huginn-backend-root", "/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec",
                   "--gpu", "7", "--output", str(out), "--protect-paths", "--direct-selector",
                   "--batch", str(batch)]
        subprocess.run(command + ["--input-only"], cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
        preflight = out.with_name(out.name + ".input.json")
        record = json.loads(preflight.read_text())
        assert record["timed_arms"] == 5 and record["formal_groups"] == 0 and record["batch"] == batch
        records.append(record)
        jobs.append(dict(key=key, batch=batch, workload="independent", output=str(out),
            command=command, preflight=str(preflight),
            preflight_sha256=hashlib.sha256(preflight.read_bytes()).hexdigest()))
    launch = dict(code_commit=revision, gpu=7, gpu_uuid="GPU-58be08bf-a633-ff91-026d-3b66305e451e",
                  model="huginn-3.5b", draft=8, formal_groups=0, development_groups=2, timed_arms=10,
                  jobs=jobs, order=[j["key"] for j in jobs], new_calibration=False,
                  evidence_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  backup_prefix="http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/")
    (root / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    (root / "preflight.json").write_text(json.dumps(records, indent=2) + "\n")
    directory = study / "20261205-huginn-direct-load"
    shutil.copyfile(directory / "driver.py", root / "driver.py")
    shutil.copyfile(__file__, root / "launcher.py")
    with (root / "worker.log").open("x") as log:
        worker = subprocess.Popen([py, str(root / "driver.py"), str(root)], cwd=repo, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (root / "worker.pid").write_text(str(worker.pid) + "\n")
    print(json.dumps(dict(root=str(root), pid=worker.pid, groups=2, timed_arms=10)))


if __name__ == "__main__":
    main(*sys.argv[1:])
