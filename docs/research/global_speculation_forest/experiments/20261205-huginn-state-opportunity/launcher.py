"""Qualify then launch two finite diagnostic groups, four observed traces."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main(revision, bundle):
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Use the full source revision")
    root = Path("/root/gs/forest-huginn-opportunity-" + revision[:7])
    root.mkdir()
    repo = root / "repo"
    # A complete source bundle avoids another layer in the old remote
    # alternate-object chain. Models/environments stay on the cluster.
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
        subprocess.run([py, "-m", "unittest", "test_forest_opportunity", "-q"], cwd=repo,
                       env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=log, stderr=subprocess.STDOUT, check=True)
    study = repo / "docs/research/global_speculation_forest/experiments"
    plan = study / "20261205-huginn-attribution-controls/candidate-plan.json.gz"
    frozen = repo / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
    evidence = repo / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
    jobs, preflights = [], []
    (repo / "results/opportunity").mkdir(parents=True)
    for batch in (64, 8):
        key = f"independent-b{batch}"
        out = repo / "results/opportunity" / key
        command = [py, "-u", "-m", "scripts.trace_huginn_opportunities",
                   "--assets", "/root/gs/LoopSpec_runtime", "--cohort",
                   "/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json",
                   "--mixed64-plan", str(frozen), "--plan", str(plan), "--evidence", str(evidence),
                   "--huginn-backend-root", "/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec",
                   "--batch", str(batch), "--gpu", "7", "--output", str(out)]
        subprocess.run(command + ["--input-only"], cwd=repo,
                       env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
        preflight = out.with_name(out.name + ".input.json")
        record = json.loads(preflight.read_text())
        assert not record["performance_measurement"] and record["tokens"] == 128
        assert record["order"] == ["separate", "shared"]
        preflights.append(record)
        jobs.append(dict(key=key, batch=batch, output=str(out), command=command,
                         preflight=str(preflight),
                         preflight_sha256=hashlib.sha256(preflight.read_bytes()).hexdigest()))
    launch = dict(code_commit=revision, gpu=7, gpu_uuid="GPU-58be08bf-a633-ff91-026d-3b66305e451e",
                  formal_groups=0, diagnostic_groups=2, planned_traces=4, timed_arms=0,
                  order=[j["key"] for j in jobs], jobs=jobs,
                  backup_prefix="http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/")
    (root / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    (root / "preflight.json").write_text(json.dumps(preflights, indent=2) + "\n")
    directory = study / "20261205-huginn-state-opportunity"
    shutil.copyfile(directory / "driver.py", root / "driver.py")
    shutil.copyfile(__file__, root / "launcher.py")
    with (root / "worker.log").open("x") as log:
        worker = subprocess.Popen([py, str(root / "driver.py"), str(root)], cwd=repo, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (root / "worker.pid").write_text(str(worker.pid) + "\n")
    print(json.dumps(dict(root=str(root), pid=worker.pid, jobs=2, traces=4, timed_arms=0)))


if __name__ == "__main__":
    main(*sys.argv[1:])
