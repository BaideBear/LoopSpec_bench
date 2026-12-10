"""Preflight and launch the finite six-cell Huginn attribution factorial."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main(revision, bundle):
    root = Path("/root/gs/forest-huginn-attribution-" + revision[:7])
    root.mkdir()
    repo = root / "repo"
    subprocess.run(["git", "clone", "--shared", "--no-checkout",
                    "/root/gs/forest-ouro-native-gate-34645cf/repo", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "fetch", bundle, "HEAD"], check=True)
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
    tests = ["test_huginn_attribution_controls", "test_recurrent_forest_shared_coda",
             "test_recurrent_quiet_execution"]
    with (root / "cpu-validation.log").open("x") as log:
        subprocess.run([py, "-m", "unittest", *tests, "-q"], cwd=repo,
                       env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=log, stderr=subprocess.STDOUT, check=True)
    selection = {"ouro-1.4b": "load_joint16_ouro", "ouro-2.6b": "load_joint16_ouro",
                 "huginn-3.5b": "load_single16_middle12_copy8_quiet_metadata"}
    (root / "candidate-selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    frozen = repo / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
    plan = repo / "results/candidate-plan.json.gz"
    subprocess.run([py, "-m", "scripts.plan_forest_mixed64", "--assets", "/root/gs/LoopSpec_runtime",
                    "--cohort", "/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json",
                    "--mixed64-plan", str(frozen), "--candidates", str(root / "candidate-selection.json"),
                    "--output", str(plan)], cwd=repo, env=env, check=True)
    evidence = repo / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
    jobs, preflights = [], []
    # High-load, diverse requests first. Every group/arm is predeclared once.
    for batch in (64, 8, 1):
        for workload in ("independent", "historical"):
            key = f"{workload}-b{batch}"
            out = repo / "results/attribution" / key
            command = [py, "-u", "-m", "scripts.run_huginn_attribution_controls",
                       "--assets", "/root/gs/LoopSpec_runtime", "--cohort",
                       "/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json",
                       "--mixed64-plan", str(frozen), "--plan", str(plan), "--evidence", str(evidence),
                       "--huginn-backend-root", "/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec",
                       "--workload", workload, "--batch", str(batch), "--gpu", "7", "--output", str(out)]
            subprocess.run(command + ["--input-only"], cwd=repo,
                           env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
            preflight = out.with_name(out.name + ".input.json")
            record = json.loads(preflight.read_text())
            assert record["timed_arms"] == 9 and record["formal_groups"] == 0
            preflights.append(record)
            jobs.append(dict(key=key, batch=batch, workload=workload, output=str(out),
                             command=command, preflight=str(preflight),
                             preflight_sha256=hashlib.sha256(preflight.read_bytes()).hexdigest()))
    launch = dict(code_commit=revision, gpu=7, gpu_uuid="GPU-58be08bf-a633-ff91-026d-3b66305e451e",
                  model="huginn-3.5b", draft=8, formal_groups=0, development_groups=6, timed_arms=54,
                  slot=0, order=[j["key"] for j in jobs],
                  original_frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
                  candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(), jobs=jobs,
                  semantic_note="Shared coda changes draft context; metadata is execution-only",
                  new_calibration=False,
                  backup_prefix="http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/")
    (root / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    (root / "preflight.json").write_text(json.dumps(preflights, indent=2) + "\n")
    directory = repo / "docs/research/global_speculation_forest/experiments/20261205-huginn-attribution-controls"
    shutil.copyfile(directory / "driver.py", root / "driver.py")
    shutil.copyfile(__file__, root / "launcher.py")
    with (root / "worker.log").open("x") as log:
        worker = subprocess.Popen([py, str(root / "driver.py"), str(root)], cwd=repo, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (root / "worker.pid").write_text(str(worker.pid) + "\n")
    print(json.dumps(dict(root=str(root), pid=worker.pid, jobs=6, timed_arms=54)))


if __name__ == "__main__":
    main(*sys.argv[1:])
