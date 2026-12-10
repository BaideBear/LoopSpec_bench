"""Original fixed64 coda-only ablation, with a common same-arena SGLang AR."""
import argparse
from copy import deepcopy
from importlib.metadata import version
import os
from pathlib import Path

from bench.common import ROOT, MODELS, digest, git_revision, project_path, read_json, write_json
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.forest_evaluation import execute_cell
from bench.recurrent.matrix import sha256_file
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA, cell_geometry
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_forest_mixed64 import configure_execution, load_executor, select_cell
from scripts.run_huginn_attribution_controls import CANDIDATE, MODEL
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu

BATCHES = (1, 2, 4, 8, 16, 32, 64)
QUOTAS = (10, 10, 10, 10, 9, 9, 6)
ORDER = ("ar", "coda_separate", "coda_shared")


def profiles_for(cell):
    if ((cell["model"], cell["target_depth"], cell["draft"], cell["workload"])
            != (MODEL, 32, 8, "independent") or cell["batch"] not in BATCHES):
        raise ValueError("Coda controls require original independent Huginn T32/d8 tiers")
    original = cell["arms"]["forest"]
    if original["alias"] != CANDIDATE:
        raise ValueError("Keep the frozen middle12 candidate")
    profiles = {"ar": deepcopy(cell["arms"]["ar"])}
    for name, shared in (("coda_separate", False), ("coda_shared", True)):
        spec = deepcopy(original)
        spec["alias"] = name
        spec["config"].update(share_readout_cache=shared, allocation="independent")
        spec.update(quiet_window=8, bulk_execution="metadata")
        profiles[name] = spec
    a, b = (deepcopy(profiles[n]) for n in ORDER[1:])
    for spec in (a, b):
        spec.pop("alias")
        spec["config"].pop("share_readout_cache")
    if a != b:
        raise ValueError("Only the coda-context factor may differ")
    return profiles


def common_cell(original, profiles, slots, records):
    if len(slots) != QUOTAS[BATCHES.index(original["batch"])]:
        raise ValueError("Keep each tier's original share of the 64 executions")
    cell = deepcopy(original)
    specs = deepcopy(original["arms"])
    specs["forest"] = deepcopy(profiles["coda_separate"])
    cell["arena"] = cell_geometry(MODEL, 8, cell["batch"], slots, records, 128,
                                  cell["share_prompt_kv"], specs)
    if not {8, 16, 24, 32} <= set(cell["arena"]["stored_readout_depths"]):
        raise ValueError("The common arena must support all separate coda banks")
    return cell


def qualify(args):
    plan, original, records, slots, _, provenance = select_cell(args)
    profiles = profiles_for(original)
    cell = common_cell(original, profiles, slots, records)
    preflight = dict(
        kind="huginn-coda-only-original-fixed64-v1", model=MODEL, draft=8, target_depth=32,
        workload="independent", batch=cell["batch"], groups=len(slots), samples=slots,
        input_sha256=[[digest(records[k][0]) for k in group] for group in slots],
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, candidate_plan_sha256=sha256_file(args.plan),
        profiles=profiles, arena=cell["arena"], original_arena=original["arena"],
        arena_scope="all_original_tier_slots_common_to_AR_separate_shared_including_R24",
        tokens=128, excluded_warmup_tokens=4, timings_per_arm_group=1,
        share_prompt_kv=cell["share_prompt_kv"], original_cost_input_provenance=provenance,
        coda_is_algorithmic_factor=True, new_calibration=False,
        ar_contract="one_same_arena_SGLang_AR_per_original_group_no_HF_AR",
        comparison_scope="within_this_run_not_spliced_absolute_throughput",
        control_definition_sha256=sha256_file(Path(__file__)), gpu_measurements=0,
    )
    return plan, cell, records, slots, profiles, preflight


def run(args):
    if args.output.exists() and not args.resume:
        raise ValueError("Preserve previous evidence")
    plan, cell, records, slots, profiles, preflight = qualify(args)
    if args.input_only:
        path = args.output.with_name(args.output.name + ".input.json")
        if path.exists():
            raise ValueError("Keep immutable qualification")
        write_json(path, preflight)
        return 0
    if args.gpu is None:
        raise ValueError("An explicit idle GPU is required")
    manifest = read_json(args.assets / "models" / MODELS[MODEL] / "benchmark_manifest.json")
    if manifest["manifest_sha256"] != cell["model_manifest_sha256"] or manifest.get("weights_verified") is not True:
        raise ValueError("Checkpoint differs from frozen input")
    with lease_directory(args.output.with_name(args.output.name + ".lease")), lease_idle_gpu(args.gpu, wait_seconds=60) as (gpu, _):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        import torch
        if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != gpu.removeprefix("GPU-"):
            raise ValueError("Pin the leased physical GPU")

        def progress(stage):
            write_json(args.output.with_name(args.output.name + ".progress.json"),
                       dict(stage=stage, pid=os.getpid()))
            print("Coda-only fixed64: " + stage, flush=True)

        progress("model_load")
        executor, backend = load_executor(args, plan, cell)
        header = dict(preflight, gpu_uuid=gpu, code_commit=git_revision(ROOT), backend_hash=backend,
                      runtime={p: version(p) for p in ("torch", "triton", "sglang", "transformers")},
                      seed=plan["seed"], context=plan["context"],
                      sources={str(p.relative_to(ROOT)): sha256_file(p)
                               for p in sorted((ROOT / "bench/recurrent").glob("*.py"))},
                      memory_configuration=dict(requested_mem_fraction_static=args.mem_fraction_static,
                          actual_mem_fraction_static=getattr(executor.bridge.runner, "mem_fraction_static", None),
                          common_to_all_arms=True))
        header.pop("gpu_measurements")

        def configure(name):
            spec = profiles[name]
            return (spec["implementation"], configure_execution(executor, cell, spec),
                    dict(loopfill=spec.get("loopfill"), forest=spec.get("config"), target_depth=32))

        warm = [Request(f"warmup/{i}", records[k][0], 4) for i, k in enumerate(slots[0])]
        for name in ORDER:
            progress("warmup/" + name)
            arm, runtime, options = configure(name)
            run_arm(runtime, warm, arm, 8, trace_admissions=False, **options)

        def measure(requests, name):
            progress("measure/" + name)
            arm, runtime, options = configure(name)
            placement = canonical_free_slot_placement(executor)
            before = dict(executor.readout_work)
            timing, sequences = measure_fixed_arm(
                runtime, requests, None, arm, 8, torch.cuda.synchronize,
                torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats,
                require_full_batch=True, formal=True, shared_ar_only=True, **options)
            timing["physical_readout"] = {k: executor.readout_work[k] - v for k, v in before.items()}
            timing["allocator_placement"] = placement
            return timing, sequences

        result = execute_cell(args.output, header, slots, records, 128, ORDER[1:], measure,
                              share_prompt_kv=cell["share_prompt_kv"], resume=args.resume)
        progress("complete")
        return 0 if result["status"] == "ok" else 1


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "cohort", "mixed64-plan", "plan", "evidence", "huginn-backend-root"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--output", type=project_path, required=True)
    cli.add_argument("--batch", type=int, choices=BATCHES, required=True)
    cli.add_argument("--gpu", type=int, choices=range(8))
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--input-only", action="store_true")
    return cli


def main():
    args = parser().parse_args()
    args.model, args.draft, args.workload = MODEL, 8, "independent"
    args.mem_fraction_static = .94
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
