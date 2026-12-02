"""Candidate cost surface for memory-bounded Huginn calibration, not a timing input."""
from argparse import ArgumentParser
from pathlib import Path

from bench.common import digest, project_path, write_json
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, sha256_file
from bench.recurrent.packloop_ragged import CostSurface
from scripts.plan_huginn_packloop_grid import BATCH, WIDTH, panel_grid
from scripts.plan_huginn_ragged_calibration import read_frozen_batches, read_single_pass_batches


def build_envelope_plan(assets, reference=None, *, cohort=None, mixed64_plan=None):
    holdout = None
    if reference is not None and cohort is None and mixed64_plan is None:
        config, checkpoint, reference_sha, panels = read_frozen_batches(assets, reference, BATCH)
        sources = dict(independent_reference_sha256=reference_sha)
    elif reference is None and cohort is not None and mixed64_plan is not None:
        from scripts.plan_huginn_packloop_holdout import build_holdout_plan

        config, checkpoint, panels = read_single_pass_batches(assets, cohort, BATCH, mixed64_plan=mixed64_plan)
        holdout = build_holdout_plan(assets, cohort=cohort, mixed64_plan=mixed64_plan)
        sources = dict(mixed64_plan_sha256=mixed64_plan[1], holdout_plan_digest=digest(holdout),
                       timing_slots_sha256={panel: digest(cases) for panel, cases, _ in panels})
    else:
        raise ValueError("Use the archived reference or the frozen cohort and mixed-batch plan")
    result = {}
    for panel, cases, records in panels:
        prompts = [[len(records[key][0]) for key in case] for case in cases]
        budget = config["tokens"] - 1
        domain = CostSurface(panel, prompts, budget)
        archived = panel_grid(panel, prompts, batch=BATCH, decode_positions=budget, width=WIDTH)
        if holdout is None:
            source_indices = {(p["shared_prompt_length"], tuple(p["contexts"])): i
                              for i, p in enumerate(archived["grid"])}
        else:
            source_indices = {(p["shared_prompt_length"], tuple(p["contexts"])): i
                              for i, p in enumerate(holdout["panels"][panel]["points"]) if p["role"] == "anchor"}
        capacity = archived["logical_slots"]
        points = []
        for key, shape in domain.points():
            prefix, contexts = shape.shared_prompt_length, shape.contexts
            last_bank = tuple(shape.paths(capacity, HUGINN_DEPTH - 1, WIDTH))
            path_sha = digest(last_bank)
            source = source_indices.get((prefix, contexts))
            if holdout is not None and source is not None:
                point = holdout["panels"][panel]["points"][source]
                if tuple(point["key"]) != key or point["last_loop_paths_sha256"] != path_sha:
                    raise ValueError("Holdout anchors use a different four-bank arena")
            points.append(dict(key=key, contexts=contexts, shared_prompt_length=prefix, active=len(contexts),
                               last_loop_paths_sha256=path_sha, reusable_grid_index=source))
        result[panel] = dict(logical_slots=capacity, kv_bytes=archived["kv_bytes"], points=points,
                             reusable_points=sum(p["reusable_grid_index"] is not None for p in points))
        grid_hash = "archived_panel_sha256" if holdout is None else "synthetic_grid_sha256"
        result[panel][grid_hash] = digest(archived)
    return dict(kind="huginn_packloop_cost_surface_plan", schema_version=1, diagnostic_only=True,
                matrix_sha256=sha256_file(CONFIG), checkpoint_sha256=checkpoint,
                panels=result, **sources)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reference", type=Path)
    inputs.add_argument("--single-pass-cohort", type=Path)
    parser.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new cost surface plan path")
    try:
        plan = build_envelope_plan(args.assets, args.reference, cohort=args.single_pass_cohort,
                                   mixed64_plan=args.mixed64_plan)
    except ValueError as error:
        parser.error(str(error))
    write_json(args.output, plan)


if __name__ == "__main__":
    main()
