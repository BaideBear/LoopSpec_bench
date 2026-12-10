"""Plan LoopFill's fixed tree-size sweep without admitting a GPU job."""

import argparse
from pathlib import Path

from bench.common import MODELS, digest, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import arena_geometry
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, OURO_DEPTH, sha256_file
from bench.recurrent.sglang_compact_kv import layer_kv_bytes


KIND = "loopfill-fixed-n-ablation-plan-v1"
BATCHES = (1, 16, 32, 64)
NODES = (8, 16, 32, 64)
LOOPFILL = dict(indexed=True, topk=2, suffix_budget=4, scale=0.7, requery=True)


def build_plan(assets, cohort, frozen):
    config = read_json(CONFIG)
    budget = config["tokens"]
    cells = []
    for model, model_spec in config["models"].items():
        root = assets / "models" / MODELS[model]
        manifest = read_json(root / "benchmark_manifest.json")
        if manifest.get("weights_verified") is not True:
            raise ValueError(f"Model weights were not verified for {model}")
        huginn = model == "huginn-3.5b"
        depth = HUGINN_DEPTH if huginn else OURO_DEPTH
        draft_depths = (4, 8) if huginn else (1, 2)
        for workload in ("historical", "independent"):
            share = huginn and workload == "historical"
            panel_path = cohort if workload == "independent" else None
            for batch in BATCHES:
                records, cases = paired64.load_cases(config, assets, panel_path, model, workload, batch)
                slots = paired64.frozen_slots(frozen, config, model, workload, batch, records, cases)
                arenas = {}
                for n in NODES:
                    rows, capacity = arena_geometry(
                        slots, records, batch=batch, depth=depth, draft=draft_depths[0], tokens=budget,
                        methods=("ar", "loopfill"), loopfill_nodes=n, share_prompt_kv=share,
                    )
                    # Allocate through the same model runner for AR and all N that
                    # fit. The byte estimate only counts the compact Huginn KV.
                    slots_by_layer = ((capacity,) * 2 + (capacity * depth,) * 4
                                      + (capacity * (1 + len(draft_depths)),) * 2)
                    required = (layer_kv_bytes(slots_by_layer, heads=55, key_dim=96, value_dim=96, element_bytes=2)
                                if huginn else None)
                    arenas[str(n)] = dict(rows=rows, logical_slots=capacity, kv_bytes=required)
                cells.append(dict(model=model, model_manifest_sha256=manifest["manifest_sha256"],
                                  workload=workload, batch=batch, dtype=model_spec["dtype"],
                                  target_depth=depth, draft_depths=draft_depths, share_prompt_kv=share,
                                  timed_cases=len(slots), slots_sha256=digest(slots), samples=slots,
                                  arenas_by_n=arenas))
    return dict(kind=KIND, matrix_sha256=sha256_file(CONFIG), mixed64_plan_sha256=frozen[1],
                cohort_sha256=config["independent_cohort_sha256"], nodes=NODES, batches=BATCHES,
                profile="native-packloop", comparison="same_gpu_sglang_ar", generation="greedy_fixed_budget",
                options=LOOPFILL, history="local-only", tokens=budget, seed=paired64.SEED, context=paired64.CONTEXT,
                timed_executions_per_arm_per_slot=1, cells=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"), required=True)
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new ablation plan path")
    write_json(args.output, build_plan(args.assets, args.cohort, args.mixed64_plan))
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()
