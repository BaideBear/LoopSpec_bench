"""One B64 development group: fixed residency, execution-only budget controls."""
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
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_forest_mixed64 import configure_execution, load_executor, select_cell
from scripts.run_huginn_attribution_controls import common_geometry, profiles_for
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu


def execution_profiles(original, *, protect_paths=False, direct=False):
    base = profiles_for(original, stage_extension=direct)
    allowed = (16, 32, 64) if direct else (64,)
    if original["batch"] not in allowed or original["workload"] != "independent":
        raise ValueError("First execution-budget screen is only original independent B64 slot0")
    profiles = dict(ar=deepcopy(base["ar"]))
    if direct and not protect_paths:
        raise ValueError("Direct selector qualification requires protected paths")
    if protect_paths:
        spec = deepcopy(base["shared_metadata_independent"])
        spec["alias"] = "shared_full"
        profiles[spec["alias"]] = spec
        variants = (("shared_path_local3", "independent", None),
                    ("shared_path_global3", "global", None))
        if direct:
            variants = (("shared_path_local_reference", "independent", "reference"),
                        ("shared_path_local_direct", "independent", "direct"),
                        ("shared_path_global_direct", "global", "direct"))
        for name, allocation, backend in variants:
            candidate = deepcopy(spec)
            candidate.update(alias=name, implementation="forest_stage_budget",
                stage_budget=dict(rows_per_request=3, allocation=allocation,
                                  priority="protected", min_active=16))
            if backend is not None:
                candidate["stage_budget"]["selection_backend"] = backend
            profiles[name] = candidate
        return profiles
    for cache in ("separate", "shared"):
        spec = deepcopy(base[f"{cache}_metadata_independent"])
        spec["alias"] = f"{cache}_full"
        profiles[spec["alias"]] = spec
        for name, allocation, priority in (
            ("local3", "independent", "probability"),
            ("global3", "global", "probability"),
            ("remaining3", "global", "remaining"),
        ):
            candidate = deepcopy(spec)
            candidate.update(alias=f"{cache}_{name}", implementation="forest_stage_budget",
                             stage_budget=dict(rows_per_request=3, allocation=allocation,
                                               priority=priority, min_active=16))
            profiles[candidate["alias"]] = candidate
    return profiles


def run(args):
    if args.output.exists():
        raise ValueError("Never replace or re-time an existing development cell")
    plan, original, records, slots, _, provenance = select_cell(args)
    protect_paths = getattr(args, "protect_paths", False)
    direct = getattr(args, "direct_selector", False)
    profiles = execution_profiles(original, protect_paths=protect_paths, direct=direct)
    cell = deepcopy(original)
    cell["arena"] = common_geometry(
        original, profiles_for(original, stage_extension=direct), slots, records)
    preflight = dict(role="huginn-direct-selector-development" if direct else
                          "huginn-protected-path-development" if protect_paths else
                          "huginn-execution-only-stage-budget-development",
        profile_family="direct" if direct else "protected" if protect_paths else "cap",
        model="huginn-3.5b", draft=8, target_depth=32, batch=args.batch, workload="independent",
        formal_groups=0, original_slot=0, samples=slots[0],
        input_sha256=[digest(records[k][0]) for k in slots[0]], tokens=128,
        original_frozen_sha256=ORIGINAL_FROZEN_SHA, candidate_plan_sha256=sha256_file(args.plan),
        evidence_archive_sha256=sha256_file(args.evidence),
        profiles=profiles, arena=cell["arena"], order=list(profiles), timed_arms=len(profiles),
        warmup_tokens=4, timed_executions_per_arm=1, new_calibration=False,
        share_prompt_kv=False, common_shared_ar=True, canonical_free_slots=True,
        original_cost_input_provenance=provenance, external_baselines_remeasured=False,
        decision_epoch="feedback, root/frontier change or dependency block",
        control_definition_sha256=sha256_file(Path(__file__)))
    if args.input_only:
        path = args.output.with_name(args.output.name + ".input.json")
        if path.exists():
            raise ValueError("Keep the preflight immutable")
        write_json(path, preflight)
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
        executor, backend_hash = load_executor(args, plan, cell)
        header = dict(preflight, code_commit=git_revision(ROOT), gpu_uuid=gpu, backend_hash=backend_hash,
                      runtime={p: version(p) for p in ("torch", "triton", "sglang", "transformers")},
                      sources={str(p.relative_to(ROOT)): sha256_file(p)
                               for p in sorted((ROOT / "bench/recurrent").glob("*.py"))},
                      memory_fraction_static=args.mem_fraction_static,
                      quiet_semantics="selected epochs retained through qualified metadata windows")

        def configure(name):
            spec = profiles[name]
            options = dict(loopfill=spec.get("loopfill"), forest=spec.get("config"), target_depth=32)
            if spec["implementation"] == "forest_stage_budget":
                options["stage_budget"] = spec["stage_budget"]
            return spec["implementation"], configure_execution(executor, cell, spec), options

        warm = [Request(f"warmup/{i}", records[k][0], 4) for i, k in enumerate(slots[0])]
        for name in profiles:
            print("warmup/" + name, flush=True)
            arm, runtime, options = configure(name)
            run_arm(runtime, warm, arm, 8, trace_admissions=False, **options)

        def measure(requests, name):
            print("measure/" + name, flush=True)
            arm, runtime, options = configure(name)
            placement = canonical_free_slot_placement(executor)
            before = dict(executor.readout_work)
            packet, sequences = measure_fixed_arm(runtime, requests, None, arm, 8,
                torch.cuda.synchronize, torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats,
                require_full_batch=True, formal=True, shared_ar_only=True, **options)
            packet["physical_readout"] = {k: executor.readout_work[k] - v for k, v in before.items()}
            packet["allocator_placement"] = placement
            return packet, sequences

        result = execute_cell(args.output, header, [slots[0]], records, 128,
                              list(profiles)[1:], measure, share_prompt_kv=False)
        print("complete/" + result["status"], flush=True)
        return 0 if result["status"] == "ok" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "cohort", "mixed64-plan", "plan", "evidence", "huginn-backend-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--gpu", type=int, choices=range(8))
    parser.add_argument("--input-only", action="store_true")
    parser.add_argument("--protect-paths", action="store_true")
    parser.add_argument("--direct-selector", action="store_true")
    parser.add_argument("--batch", type=int, choices=(16, 32, 64), default=64)
    args = parser.parse_args()
    args.model, args.draft, args.workload = "huginn-3.5b", 8, "independent"
    args.mem_fraction_static = .94
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
