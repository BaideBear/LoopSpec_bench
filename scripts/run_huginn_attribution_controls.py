"""Fixed Huginn candidate: coda-context x host execution x allocation controls.

Six previously observed slot0 groups (B1/B8/B64, historical/independent).
This is a development factorial, not a new frozen64 panel or a SOTA claim.
Shared coda changes draft context; quiet metadata is a separate execution factor.
"""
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
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu

MODEL = "huginn-3.5b"
CANDIDATE = "load_single16_middle12_copy8_quiet_metadata"
FACTORS = tuple((cache, execution, allocation)
                for cache in ("separate", "shared")
                for execution in ("plain", "metadata")
                for allocation in ("global", "independent"))
ORDER = ("ar", *(f"{c}_{e}_{a}" for c, e, a in FACTORS))


def profiles_for(cell, *, stage_extension=False):
    if (cell["model"], cell["target_depth"], cell["draft"]) != (MODEL, 32, 8):
        raise ValueError("Attribution requires the fixed Huginn target32/d8 panel")
    batches = (1, 8, 16, 32, 64) if stage_extension else (1, 8, 64)
    if cell["workload"] not in ("historical", "independent") or cell["batch"] not in batches:
        raise ValueError("Only the six predeclared development cells are supported")
    original = cell["arms"]["forest"]
    if original["alias"] != CANDIDATE:
        raise ValueError("Keep the original middle12 candidate; no new parameter search")
    profiles = {"ar": deepcopy(cell["arms"]["ar"])}
    for cache, execution, allocation in FACTORS:
        name = f"{cache}_{execution}_{allocation}"
        spec = deepcopy(original)
        spec["alias"] = name
        spec["config"].update(share_readout_cache=cache == "shared", allocation=allocation)
        spec.update(quiet_window=8 if execution == "metadata" else 1,
                    bulk_execution="metadata" if execution == "metadata" else None)
        profiles[name] = spec
    same = deepcopy(profiles["shared_metadata_global"])
    same["alias"] = original["alias"]
    if digest(same) != digest(original) or tuple(profiles) != ORDER:
        raise ValueError("Factorial changed the original candidate beyond its named factors")
    return profiles


def common_geometry(cell, profiles, slots, records):
    # Include the formerly unused R24 coda bank for separate-depth contexts.
    # All arms share this same actual-slot arena, including AR and shared coda.
    specs = deepcopy(cell["arms"])
    specs["forest"] = deepcopy(profiles["separate_plain_global"])
    return cell_geometry(cell["model"], cell["draft"], cell["batch"],
                         [slots[0]], records, 128, cell["share_prompt_kv"], specs)


def run(args):
    if args.output.exists() and not args.resume:
        raise ValueError("Preserve existing evidence; choose a new output directory")
    plan, original, records, slots, _, provenance = select_cell(args)
    profiles = profiles_for(original)
    cell = deepcopy(original)
    cell["arena"] = common_geometry(original, profiles, slots, records)
    assert set((8, 16, 24, 32)) <= set(cell["arena"]["stored_readout_depths"])
    preflight = dict(
        role="observed_huginn_attribution_factorial_not_full64", formal_groups=0,
        original_frozen_sha256=ORIGINAL_FROZEN_SHA,
        candidate_plan_sha256=sha256_file(args.plan), model=MODEL, target_depth=32, draft=8,
        workload=cell["workload"], batch=cell["batch"], original_slot=0,
        samples=slots[0], input_sha256=[digest(records[k][0]) for k in slots[0]],
        profiles=profiles, original_arena=original["arena"], arena=cell["arena"],
        arena_scope="actual_original_slot0_common_all_arms_including_separate_R24_coda",
        original_cell_slots_sha256=digest(slots), timed_arms=len(profiles), tokens=128,
        share_prompt_kv=cell["share_prompt_kv"], canonical_free_slots=True,
        candidate_source=original["arms"]["forest"]["alias"],
        factors=dict(coda_context=["separate", "shared"], host_execution=["plain", "metadata"],
                     allocation=["global", "independent"]),
        semantic_note="Shared coda changes shallow draft context; not kernel-equivalent",
        original_cost_input_provenance=provenance,
        packloop_measured=False, new_calibration=False,
        control_definition_sha256=sha256_file(Path(__file__)), gpu_measurements=0,
    )
    if args.input_only:
        path = args.output.with_name(args.output.name + ".input.json")
        if path.exists():
            raise ValueError("Keep immutable input qualification")
        write_json(path, preflight)
        return 0
    if args.gpu is None:
        raise ValueError("A timed factorial needs an explicit idle GPU")
    manifest = read_json(args.assets / "models" / MODELS[MODEL] / "benchmark_manifest.json")
    if manifest["manifest_sha256"] != cell["model_manifest_sha256"] or manifest.get("weights_verified") is not True:
        raise ValueError("Checkpoint manifest differs from the frozen model")
    with lease_directory(args.output.with_name(args.output.name + ".lease")), lease_idle_gpu(args.gpu, wait_seconds=60) as (gpu, _):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        import torch
        if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != gpu.removeprefix("GPU-"):
            raise ValueError("Pin exactly the leased GPU")

        def progress(stage):
            write_json(args.output.with_name(args.output.name + ".progress.json"),
                       dict(stage=stage, pid=os.getpid()))
            print("Huginn attribution: " + stage, flush=True)

        progress("model_load")
        executor, backend_hash = load_executor(args, plan, cell)
        header = dict(preflight, kind="huginn-attribution-factorial-v1",
                      gpu_uuid=gpu, code_commit=git_revision(ROOT), backend_hash=backend_hash,
                      runtime={p: version(p) for p in ("torch", "triton", "sglang", "transformers")},
                      sources={str(p.relative_to(ROOT)): sha256_file(p)
                               for p in sorted((ROOT / "bench/recurrent").glob("*.py"))},
                      seed=plan["seed"], context=plan["context"], timed_executions_per_successful_arm=1,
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

        result = execute_cell(args.output, header, [slots[0]], records, 128, ORDER[1:],
                              measure, share_prompt_kv=cell["share_prompt_kv"], resume=args.resume)
        progress("complete")
        return 0 if result["status"] == "ok" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "cohort", "mixed64-plan", "plan", "evidence", "huginn-backend-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--workload", choices=("historical", "independent"), required=True)
    parser.add_argument("--batch", type=int, choices=(1, 8, 64), required=True)
    parser.add_argument("--gpu", type=int, choices=range(8))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--input-only", action="store_true")
    args = parser.parse_args()
    args.model, args.draft = MODEL, 8
    # An actual-slot arena reduces reserved KV; retain an explicit common
    # independent B64 budget rather than silently changing a failed arm.
    args.mem_fraction_static = .94 if (args.batch, args.workload) == (64, "independent") else None
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
