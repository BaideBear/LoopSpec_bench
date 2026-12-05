"""Finite, untimed diagnostic on original independent slot0 B8/B64 inputs."""
import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path

from bench.common import ROOT, MODELS, digest, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import run_arm
from bench.recurrent.forest import ForestConfig
from bench.recurrent.forest_evaluation import seal, unseal
from bench.recurrent.forest_opportunity import OpportunityController, summarize
from bench.recurrent.matrix import sha256_file
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_forest_mixed64 import configure_execution, load_executor, select_cell
from scripts.run_huginn_attribution_controls import common_geometry, profiles_for
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu

REFERENCE = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-attribution-controls"


def qualification(args):
    plan, original, records, slots, _, _ = select_cell(args)
    profiles = profiles_for(original)
    cell = deepcopy(original)
    cell["arena"] = common_geometry(original, profiles, slots, records)
    reference_path = REFERENCE / f"independent-b{args.batch}.json.gz"
    reference = unseal(reference_path)
    assert reference["status"] == "ok"
    assert all(v == [None] * args.batch
               for v in reference["cases"][0]["first_shared_ar_difference"].values())
    assert digest(reference["arena"]) == digest(cell["arena"])
    assert reference["samples"] == list(slots[0])
    for cache in ("separate", "shared"):
        assert digest(reference["profiles"][f"{cache}_plain_independent"]) == digest(
            profiles[f"{cache}_plain_independent"])
    binding = dict(
        kind="huginn-partial-state-opportunity-trace-v1", formal_groups=0,
        performance_measurement=False, causal_counterfactual=False,
        model=args.model, draft=8, batch=args.batch, workload="independent", original_slot=0,
        code_commit=git_revision(ROOT), original_frozen_sha256=ORIGINAL_FROZEN_SHA,
        candidate_plan_sha256=sha256_file(args.plan), reference_sha256=sha256_file(reference_path),
        samples=list(slots[0]), input_sha256=[digest(records[k][0]) for k in slots[0]],
        arena=cell["arena"], tokens=128, warmup_tokens=4,
        configurations={c: profiles[f"{c}_plain_independent"] for c in ("separate", "shared")},
        order=["separate", "shared"], new_calibration=False,
        quiet_window=1, reason="Observe every step; elapsed time excluded from speed comparisons",
    )
    return plan, cell, records, slots, reference, binding


def run(args):
    if args.output.exists():
        raise ValueError("Preserve diagnostic evidence; do not rerun an existing output")
    plan, cell, records, slots, reference, binding = qualification(args)
    if args.input_only:
        target = args.output.with_name(args.output.name + ".input.json")
        if target.exists():
            raise ValueError("Do not replace a preflight")
        write_json(target, binding)
        return 0
    if args.gpu is None:
        raise ValueError("Explicit idle GPU required")
    manifest = read_json(args.assets / "models" / MODELS[args.model] / "benchmark_manifest.json")
    if manifest["manifest_sha256"] != cell["model_manifest_sha256"] or manifest.get("weights_verified") is not True:
        raise ValueError("Model identity differs from frozen input")
    with lease_directory(args.output.with_name(args.output.name + ".lease")), lease_idle_gpu(
            args.gpu, wait_seconds=60) as (gpu, _):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        import torch
        if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != gpu.removeprefix("GPU-"):
            raise ValueError("Pin only the leased physical GPU")
        args.output.mkdir(parents=True)
        seal(args.output / "binding.json", dict(binding, gpu_uuid=gpu))
        executor, backend_hash = load_executor(args, plan, cell)
        outputs = {}
        requests = [Request(paired64.request_id(0, k, i), records[k][0], 128)
                    for i, k in enumerate(slots[0])]
        for cache in binding["order"]:
            print(f"trace/{cache}", flush=True)
            spec = binding["configurations"][cache]
            runtime = configure_execution(executor, cell, spec)
            run_arm(runtime, [Request(f"warmup/{i}", r.prompt, 4) for i, r in enumerate(requests)],
                    "forest", 8, loopfill=spec["loopfill"], forest=spec["config"], target_depth=32)
            placement = canonical_free_slot_placement(executor)
            before_readout = dict(executor.readout_work)
            trace_path = args.output / f"{cache}.jsonl.gz"
            with gzip.open(trace_path, "xt", encoding="utf-8") as stream:
                def emit(event):
                    stream.write(json.dumps(event, separators=(",", ":")) + "\n")
                controller = OpportunityController(
                    32, (4, 8), config=ForestConfig(**spec["config"]),
                    loopfill=spec["loopfill"], batch_capacity=args.batch, sink=emit)
                result = runtime.run(requests, controller.make_policy, batch_policy=controller)
            torch.cuda.synchronize()
            old = reference["cases"][0]["arms"][f"{cache}_plain_independent"]
            ar = reference["cases"][0]["arms"]["ar"]
            actual = [dict(request_id=r.request_id,
                           output_sha256=digest(result.requests[r.request_id].tokens),
                           output_tokens=len(result.requests[r.request_id].tokens),
                           loop_rows=result.requests[r.request_id].loop_rows,
                           loop_steps=result.requests[r.request_id].loop_steps) for r in requests]
            assert all(all(r[k] == saved[k] for k in r) for r, saved in zip(actual, old["requests"], strict=True))
            assert all(r["output_sha256"] == saved["output_sha256"]
                       for r, saved in zip(actual, ar["requests"], strict=True))
            readout = {k: executor.readout_work[k] - v for k, v in before_readout.items()}
            assert readout == old["physical_readout"]
            assert result.forwards == old["recurrent_forwards"]
            assert controller.diagnostics()["work"] == old["forest"]["work"]
            with gzip.open(trace_path, "rt") as stream:
                analysis = summarize(json.loads(line) for line in stream)
            assert analysis["counts"]["executed_rows"] == sum(r["loop_rows"] for r in actual)
            outputs[cache] = dict(trace_sha256=sha256_file(trace_path), trace_bytes=trace_path.stat().st_size,
                                  requests=actual, physical_readout=readout,
                                  forest=controller.diagnostics(), analysis=analysis,
                                  allocator_placement=placement, matches_recorded_control=True,
                                  matches_recorded_common_ar=True)
            seal(args.output / f"{cache}-summary.json", outputs[cache])
        seal(args.output / "result.json.gz", dict(binding, gpu_uuid=gpu, backend_hash=backend_hash,
                                                 status="ok", outputs=outputs))
        print("complete", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "cohort", "mixed64-plan", "plan", "evidence", "huginn-backend-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--batch", type=int, choices=(8, 64), required=True)
    parser.add_argument("--gpu", type=int, choices=range(8))
    parser.add_argument("--input-only", action="store_true")
    args = parser.parse_args()
    args.model, args.draft, args.workload = "huginn-3.5b", 8, "independent"
    args.mem_fraction_static = .94 if args.batch == 64 else None
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
