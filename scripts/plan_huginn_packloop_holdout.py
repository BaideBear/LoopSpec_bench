"""Plan measured-vs-interpolated cost checks on frozen Huginn batch shapes."""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from bench.common import digest, project_path, write_json
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, sha256_file
from scripts.huginn_packloop_cost_surface import CostSurface
from scripts.plan_huginn_packloop_grid import BATCH, WIDTH, panel_grid
from scripts.plan_huginn_ragged_calibration import RaggedKVPlan, ragged_plan, read_frozen_batches, read_single_pass_batches


HOLDOUT_KIND = "huginn_packloop_cost_holdout_plan"
ACTIVE_COUNTS = (16, 32, 64)


@dataclass(frozen=True)
class FrozenShape:
    view: RaggedKVPlan

    @property
    def contexts(self):
        return self.view.contexts

    def paths(self, capacity, loop, width):
        if capacity < self.view.capacity:
            raise ValueError("Frozen batch needs more KV slots than the admitted arena")
        plan = replace(self.view, capacity=capacity)
        return (plan.paths(row, loop, width) for row in range(len(plan.prompt_paths)))


def frozen_shape(point):
    """Rebuild the full lease before selecting active rows; do not repack the tail."""
    base = ragged_plan([range(n) for n in point["prompt_lengths"]], point["budget"], WIDTH,
                       share_identical_prompts=point["shared_prompt_length"] != 0)
    return FrozenShape(base.select_rows(point["active_rows"]).at_progress(point["generated_by_row"]))


def holdout_points(domain, prompts, cases, budget, capacity, counts):
    knots = dict(domain.points())
    share = domain.panel == "historical"
    required, heldout, seen = set(), [], set()
    for case, lengths in zip(cases, prompts, strict=True):
        prefix = lengths[0] if share else 0
        ranked = sorted(range(len(case)), key=lambda i: (lengths[i], i))
        for n in counts:
            rows = tuple(sorted(ranked[i * (len(case) - 1) // (n - 1)] for i in range(n)))
            longest = max(range(n), key=lambda i: lengths[rows[i]])
            skewed = [i * budget // (n - 1) for i in range(n)]
            skewed[longest], skewed[-1] = skewed[-1], skewed[longest]
            for name, progress in (("quarter", [budget // 4] * n), ("skewed", skewed)):
                metadata = dict(role="holdout", first_sample=case[0], case_sha256=digest(case), phase=name,
                                active=n, active_rows=rows, shared_prompt_length=prefix,
                                prompt_lengths=lengths, generated_by_row=progress, budget=budget)
                shape = frozen_shape(metadata)
                weights = tuple(domain.weights(shape.contexts, prefix))
                paths = tuple(shape.paths(capacity, HUGINN_DEPTH - 1, WIDTH))
                path_sha = digest(paths)
                # An anchor is not evidence about interpolation accuracy.
                if len(weights) < 2 or path_sha in seen:
                    continue
                seen.add(path_sha)
                required.update(key for key, _ in weights)
                heldout.append(dict(metadata, contexts=shape.contexts, last_loop_paths_sha256=path_sha,
                                    weights=[dict(key=key, weight=float(weight)) for key, weight in weights]))
    if {point["active"] for point in heldout} != set(counts):
        raise ValueError("Frozen controls did not cover every selected active batch size")
    anchors = []
    for key in sorted(required):
        shape = knots[key]
        paths = tuple(shape.paths(capacity, HUGINN_DEPTH - 1, WIDTH))
        anchors.append(dict(role="anchor", key=key, contexts=shape.contexts, active=len(shape.contexts),
                            shared_prompt_length=shape.shared_prompt_length, last_loop_paths_sha256=digest(paths)))
    return anchors + heldout


def build_holdout_plan(assets, reference=None, *, cohort=None, mixed64_plan=None):
    if reference is not None and cohort is None and mixed64_plan is None:
        config, checkpoint, reference_sha, panels = read_frozen_batches(assets, reference, BATCH)
        sources = dict(independent_reference_sha256=reference_sha)
    elif reference is None and cohort is not None and mixed64_plan is not None:
        config, checkpoint, panels = read_single_pass_batches(assets, cohort, BATCH, mixed64_plan=mixed64_plan)
        sources = dict(canonical_sha256=config["canonical"]["sha256"],
                       independent_cohort_sha256=config["independent_cohort_sha256"],
                       mixed64_plan_sha256=mixed64_plan[1],
                       timing_slots_sha256={panel: digest(cases) for panel, cases, _ in panels})
    else:
        raise ValueError("Use the archived reference or the frozen cohort and mixed-batch plan")
    output = {}
    budget = config["tokens"] - 1
    for panel, cases, records in panels:
        prompts = [tuple(len(records[key][0]) for key in case) for case in cases]
        # Independently stress the largest working set in each frozen dataset.
        selected = [
            max((i for i, case in enumerate(cases) if case[0].split(":", 1)[0] == dataset),
                key=lambda i: (sum(prompts[i]), max(prompts[i]), cases[i]))
            for dataset in config["datasets"]
        ]
        arena = panel_grid(panel, prompts, batch=BATCH, decode_positions=budget, width=WIDTH)
        points = holdout_points(CostSurface(panel, prompts, budget), [prompts[i] for i in selected],
                                [cases[i] for i in selected], budget, arena["logical_slots"], ACTIVE_COUNTS)
        output[panel] = dict(logical_slots=arena["logical_slots"], kv_bytes=arena["kv_bytes"],
                             max_context=arena["max_context"], points=points)
    return dict(kind=HOLDOUT_KIND, schema_version=1, diagnostic_only=True, batch=BATCH,
                matrix_sha256=sha256_file(CONFIG), checkpoint_sha256=checkpoint,
                panels=output, **sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reference", type=Path)
    inputs.add_argument("--single-pass-cohort", type=Path)
    parser.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new holdout plan path")
    try:
        plan = build_holdout_plan(args.assets, args.reference, cohort=args.single_pass_cohort,
                                  mixed64_plan=args.mixed64_plan)
    except ValueError as error:
        parser.error(str(error))
    write_json(args.output, plan)


if __name__ == "__main__":
    main()
