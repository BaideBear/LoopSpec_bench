"""Prepare the original Huginn fixed64 panel for two independent H800 replicas."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

from bench.common import ROOT, digest, git_revision, read_json
from bench.recurrent.forest_evaluation import unseal
from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA
from scripts.run_forest_mixed64 import protected_execution_cell, select_cell
from scripts.prepare_h800_toolchain import qualify

BATCHES = (64, 32, 16, 8, 4, 2, 1)
SOURCE = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-protected64-independent"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    root = args.root.resolve()
    if ROOT != root / "repo" or (root / "launch.json").exists():
        raise ValueError("Use the new owned H800 directory and never overwrite a launch")
    preparation = read_json(root / "preparation.json")
    if not preparation["source_package_versions_matched"] or preparation["gpu_executions"] != 0:
        raise ValueError("Finish CPU environment verification first")
    runtime = root / "runtime"
    py = runtime / ".venvs/loopspec/bin/python"
    environment = read_json(root / "execution-environment.json")
    toolkit = Path(environment.get("CUDA_HOME", "")).resolve()
    if not toolkit.is_relative_to(root):
        raise ValueError("Use the copied CUDA toolkit inside the owned H800 directory")
    nvcc = subprocess.check_output([str(toolkit / "bin/nvcc"), "--version"], text=True)
    release = re.search(r"release (\d+)\.(\d+)", nvcc)
    if release is None or tuple(map(int, release.groups())) < (12, 9):
        raise ValueError("H800 DeepGEMM requires the available NVCC >=12.9 before GPU admission")
    # A modern compiler can still reject mismatched CUDA runtime/CCCL headers.
    # Catch this before seven model loads and keep the generated cubin/log.
    compiler_qualification = qualify(root, toolkit)
    if environment.get("SGLANG_DG_CACHE_DIR") != str(root / "cache/deep_gemm"):
        raise ValueError("SGLang DeepGEMM must use the private project cache")
    frozen = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
    plan, archive = ROOT / "results/candidate-plan.json.gz", ROOT / "results/exact-input-closure.tar.gz"
    old = read_json(SOURCE / "launch.json")
    if (sha256(plan.read_bytes()).hexdigest() != old["candidate_plan_sha256"]
            or sha256(archive.read_bytes()).hexdigest() != old["evidence_archive_sha256"]):
        raise ValueError("Use byte-identical original candidate and cost closure; no new calibration")
    jobs, preflights = [], []
    for i, batch in enumerate(BATCHES):
        selection = SimpleNamespace(plan=plan, assets=runtime,
            cohort=runtime / "data/loopspec_bench/cohort.json", mixed64_plan=frozen,
            evidence=archive, model="huginn-3.5b", draft=8, workload="independent",
            batch=batch, mem_fraction_static=.94)
        _, original, records, slots, _, provenance = select_cell(selection)
        cell = protected_execution_cell(original, 64)
        source_job, = [j for j in old["jobs"] if j["batch"] == batch]
        if (digest(cell), len(slots)) != (source_job["cell_sha256"], source_job["groups"]):
            raise ValueError("H800 cell differs from the completed A800 panel")
        out = ROOT / f"results/h80064/independent-b{batch}"
        # GPU selection is a controller responsibility. Each job uses one GPU,
        # its own same-card AR, and the original full external batch.
        command = [str(py), "-u", "-m", "scripts.run_forest_mixed64",
            "--assets", str(runtime), "--cohort", str(selection.cohort),
            "--mixed64-plan", str(frozen), "--plan", str(plan), "--evidence", str(archive),
            "--model", "huginn-3.5b", "--draft", "8", "--workload", "independent",
            "--batch", str(batch), "--output", str(out),
            "--huginn-backend-root", str(runtime / "local/huginn_backends/loopspec"),
            "--canonical-free-slots", "--mem-fraction-static", "0.94",
            "--protected-min-active", "64", "--allow-h800-cost-transfer"]
        jobs.append(dict(key=f"independent-b{batch}", batch=batch, groups=len(slots),
                         replica=i % 2, cell_sha256=digest(cell), output=str(out), command=command))
        preflights.append(dict(batch=batch, groups=len(slots), slots_sha256=digest(slots),
            input_sha256=original["input_sha256"], original_cell_sha256=digest(original),
            execution_cell_sha256=digest(cell), cost_provenance=provenance))
    if sum(j["groups"] for j in jobs) != 64:
        raise ValueError("The panel must have exactly 64 original batch groups")
    launch = dict(kind="huginn-h800-original-fixed64", code_commit=git_revision(ROOT),
        original_a800_execution_source=old["code_commit"],
        model="huginn-3.5b", target_depth=32, draft=8, workload="independent",
        planned_groups=64, timed_arms_per_group=12, planned_timed_arms=768,
        methods=[*BASELINES, "forest_full", "forest"], jobs=jobs, hardware="NVIDIA H800 PCIe",
        max_actual_inference_gpus=2, gpu_holders_allowed=False, replica_parallelism=2,
        tensor_parallelism=1, same_card_AR_per_group=True, tokens=128, warmup_tokens=4,
        timings_per_arm_group=1, new_calibration=False,
        explicit_h800_cost_transfer=True, scheduling_costs_remeasured_on_h800=False,
        candidate_plan_sha256=old["candidate_plan_sha256"],
        evidence_archive_sha256=old["evidence_archive_sha256"],
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA,
        runner_sha256=sha256((ROOT / "scripts/run_forest_mixed64.py").read_bytes()).hexdigest(),
        execution_environment=environment, nvcc_version=nvcc,
        cpu_compiler_qualification=compiler_qualification,
        execution_environment_sha256=sha256((root / "execution-environment.json").read_bytes()).hexdigest(),
        backup_prefix="http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/n33-h800/",
        comparison_scope="Same frozen cells on H800; retain per-GPU rows, no two-GPU aggregate throughput",
        created=datetime.now(timezone.utc).isoformat())
    (root / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    (root / "preflight.json").write_text(json.dumps(preflights, indent=2) + "\n")
    (root / "status.json").write_text(json.dumps(dict(stage="prepared", completed_groups=0,
        gpu_executions=0, gpu_holders_started=0), indent=2) + "\n")
    print(json.dumps(dict(stage="prepared", planned_groups=64, planned_timed_arms=768,
                          gpu_executions=0, tensor_parallelism=1)))


if __name__ == "__main__":
    main()
