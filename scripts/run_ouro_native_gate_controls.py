"""Predeclared R1/R2 native gate thresholds; retain R3 and full target verification."""
import argparse
from copy import deepcopy
from pathlib import Path

from bench.common import project_path
from scripts.probe_forest import ARMS
from scripts.run_ouro_depth_breadth_controls import profiles_for as original_profiles
from scripts.run_ouro_mid_controls import run as run_controls

ORDER = ("ar", "wavefront", "loopspec", "loopspec_dual", "copyloop",
         "loopcache1", "loopcache2", "loopcache3", "loopfill", "packloop",
         "forest_unit_fast", "gate0", "gate01", "gate05", "linear_split")


def profiles_for(cell):
    original = original_profiles(cell)
    result = {name: deepcopy(original[name]) for name in ORDER[:10]}
    implementation, options, config = deepcopy(ARMS["ouro_readout_unit_fast"])
    result["forest_unit_fast"] = dict(deepcopy(original["forest"]), implementation=implementation,
        alias="ouro_readout_unit_fast", loopfill=options, config=config, draft_depths=(1, 2, 3))
    for name, threshold in (("gate0", 0), ("gate01", .1), ("gate05", .5)):
        result[name] = dict(deepcopy(result["forest_unit_fast"]),
                            implementation="forest_native_gate",
                            alias="ouro_native_"+name, native_gate_threshold=threshold)
    result["linear_split"] = deepcopy(original["linear_split"])
    if tuple(result) != ORDER:
        raise ValueError("Native gate control order changed")
    return result


def run(args):
    return run_controls(args, profiles_factory=profiles_for, arena_forest="gate01",
        role="observed_frozen_ouro_native_gate_screen_not_full64",
        kind="ouro-frozen-native-gate-controls-v1",
        scope="Original Ouro14 historical slot0 B1/B16/B64; native gate 0/.1/.5 after R1/R2 core, R3/target protected; not full64",
        definition_path=Path(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "cohort", "mixed64-plan", "plan", "evidence"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--model", choices=("ouro-1.4b",), required=True)
    parser.add_argument("--batch", type=int, choices=(1, 16, 64), required=True)
    parser.add_argument("--gpu", type=int, choices=range(8))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--input-only", action="store_true")
    args = parser.parse_args()
    args.draft = 1
    args.workload = "historical"
    args.mem_fraction_static = None
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
