"""Plan distinct-bank attention controls from the full frozen Huginn batches."""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from bench.common import MODELS, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.matrix import (
    CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE, historical_records, independent_batches,
    load_reference, sha256_file, verify_reference_job,
)
from bench.recurrent.sglang_compact_kv import layer_kv_bytes
from scripts.run_shared_a800_cell import verify_independent_reference


@dataclass(frozen=True)
class RaggedKVPlan:
    """One loop's synthetic physical addresses, before adding its loop offset."""

    prompt_paths: tuple[range, ...]
    private_paths: tuple[range, ...]
    capacity: int
    generated: int
    max_width: int
    generated_by_row: tuple[int, ...] | None = None

    def at_progress(self, values):
        """Use different visible decode lengths without relocating any request's lease."""
        values = tuple(values)
        if (len(values) != len(self.prompt_paths)
                or any(type(n) is not int or not 0 <= n <= self.generated for n in values)):
            raise ValueError("Progress must cover each request within its reserved decode budget")
        return replace(self, generated_by_row=values)

    def select_rows(self, indices):
        """Drop completed requests without relocating live KV or changing loop strides."""
        rows = tuple(indices)
        if (not rows or any(type(row) is not int or not 0 <= row < len(self.prompt_paths) for row in rows)
                or rows != tuple(sorted(set(rows)))):
            raise ValueError("Active rows must be distinct and preserve frozen order")
        progress = self.generated_by_row
        return replace(self, prompt_paths=tuple(self.prompt_paths[row] for row in rows),
                       private_paths=tuple(self.private_paths[row] for row in rows),
                       generated_by_row=None if progress is None else tuple(progress[row] for row in rows))

    @property
    def contexts(self):
        progress = self.generated_by_row
        if progress is None:
            return tuple(len(path) + self.generated for path in self.prompt_paths)
        return tuple(len(path) + n for path, n in zip(self.prompt_paths, progress, strict=True))

    def paths(self, row, loop, width):
        if not 0 <= row < len(self.prompt_paths) or not 0 <= loop < HUGINN_DEPTH or not 1 <= width <= self.max_width:
            raise ValueError("Ragged attention row outside the configured arena")
        offset = loop * self.capacity
        tail = self.private_paths[row]
        generated = self.generated if self.generated_by_row is None else self.generated_by_row[row]
        prefix = tuple(offset + slot for slot in self.prompt_paths[row]) + tuple(
            offset + slot for slot in tail[:generated]
        )
        writes = tuple(offset + slot for slot in tail[generated:generated + width])
        return prefix, writes


def ragged_plan(prompts, generated, max_width, *, share_identical_prompts):
    if (not prompts or any(not prompt for prompt in prompts)
            or type(generated) is not int or generated < 0
            or type(max_width) is not int or max_width < 1):
        raise ValueError("Ragged calibration requires nonempty prompts and a valid output budget")
    # Slot 0 is reserved. Only immutable prompt KV may alias between requests.
    cursor, shared, paths, private = 1, {}, [], []
    for prompt in prompts:
        key = tuple(prompt)
        region = shared.get(key) if share_identical_prompts else None
        if region is None:
            region = range(cursor, cursor + len(prompt))
            cursor = region.stop
            if share_identical_prompts:
                shared[key] = region
        paths.append(region)
        private.append(range(cursor, cursor + generated + max_width))
        cursor = private[-1].stop
    return RaggedKVPlan(tuple(paths), tuple(private), cursor - 1, generated, max_width)


def read_huginn_checkpoint(assets):
    model = "huginn-3.5b"
    config = read_json(CONFIG)
    model_root = assets / "models" / MODELS[model]
    manifest = read_json(model_root / "benchmark_manifest.json")
    shape = read_json(model_root / "config.json")
    if (manifest["weights_verified"] is not True
            or (shape["num_key_value_heads"], shape["head_dim"], shape["n_layers_in_recurrent_block"]) != (55, 96, 4)):
        raise ValueError("Expected the verified Huginn-3.5B checkpoint")
    return config, manifest["manifest_sha256"]


def read_frozen_batches(assets, reference, batch):
    model = "huginn-3.5b"
    config, checkpoint = read_huginn_checkpoint(assets)
    historical, _ = historical_records(config, assets, model, checkpoint)
    hashes = verify_independent_reference(SimpleNamespace(model=model, assets=assets, reference=reference, batch=batch),
                                         config)
    job = verify_reference_job(reference, model, config["models"][model]["dtype"], config["tokens"],
                               job_sha=hashes[str(reference.with_suffix(".job.json"))])
    expanded = load_reference(reference, model, checkpoint, config["tokens"], job_id=job["id"],
                              initial_state=HUGINN_INITIAL_STATE)
    if sha256_file(reference) != hashes[str(reference)]:
        raise ValueError("The independent reference changed during verification")
    return config, checkpoint, hashes[str(reference)], (
        ("historical", [(key,) * batch for key in historical], historical),
        ("independent", independent_batches(expanded, historical, config["datasets"],
                                            config["independent_samples_per_dataset"], batch), expanded),
    )


def read_single_pass_batches(assets, cohort, batch, *, mixed64_plan=None):
    config, checkpoint = read_huginn_checkpoint(assets)
    inputs = {
        assets / config["canonical"]["path"]: config["canonical"]["sha256"],
        cohort: config["independent_cohort_sha256"],
    }
    panels = []
    for name in ("historical", "independent"):
        records, cases = paired64.load_cases(
            config, assets, cohort if name == "independent" else None, "huginn-3.5b", name, batch,
        )
        slots = paired64.frozen_slots(mixed64_plan, config, "huginn-3.5b", name, batch, records, cases)
        panels.append((name, slots, records))
    if inputs != {path: sha256_file(path) for path in inputs}:
        raise ValueError("Frozen input files changed while planning")
    return config, checkpoint, panels


def bounds(prompts, generated, width, case):
    def bytes_for(slots, idle):
        return layer_kv_bytes((slots * HUGINN_DEPTH,) * 4 + (idle,) * 4,
                              heads=55, key_dim=96, value_dim=96, element_bytes=2)

    unique = ragged_plan(prompts, generated, width, share_identical_prompts=False)
    shared = ragged_plan(prompts, generated, width, share_identical_prompts=True)
    max_context = max(map(len, prompts)) + generated
    homogeneous = (max_context + width) * len(prompts)
    return dict(first_sample=case[0], case_sha256=digest(case), prompt_lengths=list(map(len, prompts)),
                max_context=max_context, ragged_unshared_kv_bytes=bytes_for(unique.capacity, 1),
                ragged_shared_kv_bytes=bytes_for(shared.capacity, 1),
                homogeneous_distinct_kv_bytes=bytes_for(homogeneous, homogeneous))


def _progress_shapes(plan, width):
    prompts, generated = plan.prompt_paths, plan.generated
    advanced = max(range(len(prompts)), key=lambda i: len(prompts[i]))
    skewed = [i * generated // max(1, len(prompts) - 1) for i in range(len(prompts))]
    skewed[advanced], skewed[-1] = skewed[-1], skewed[advanced]
    shapes = {
        "start": [0] * len(prompts),
        "midpoint": [generated // 2] * len(prompts),
        "skewed": skewed,
        "last": [generated] * len(prompts),
    }
    for name, lengths in shapes.items():
        view = plan.at_progress(lengths)
        routes = [view.paths(row, HUGINN_DEPTH - 1, width) for row in range(len(prompts))]
        owners = {slot for prefix, _ in routes for slot in prefix}
        writes = {slot for _, candidate in routes for slot in candidate}
        prompt_slots = sum(map(len, set(prompts)))
        visible = owners | writes
        if (len(owners) != prompt_slots + sum(lengths) or len(writes) != len(prompts) * width
                or owners & writes or min(visible) <= (HUGINN_DEPTH - 1) * plan.capacity
                or max(visible) > HUGINN_DEPTH * plan.capacity
                or tuple(len(prefix) for prefix, _ in routes) != view.contexts):
            raise ValueError("Ragged progress does not preserve private decode paths and exact contexts")
        yield dict(shape=name, generated_by_row=lengths, contexts=list(view.contexts),
                   visible_history_slots=len(owners), candidate_slots=len(writes), route_sha256=digest(routes))


def progress_shapes(prompts, generated, width, *, share_identical_prompts):
    plan = ragged_plan(prompts, generated, width, share_identical_prompts=share_identical_prompts)
    yield from _progress_shapes(plan, width)


def tail_progress_shapes(plan, width, active):
    """Use evenly spaced prompt-length ranks for a partial-occupancy control."""
    count = len(plan.prompt_paths)
    if type(active) is not int or not 2 <= active < count:
        raise ValueError("Tail active count must be at least two and below the frozen batch")
    ranked = sorted(range(count), key=lambda row: (len(plan.prompt_paths[row]), row))
    indices = sorted(ranked[i * (count - 1) // (active - 1)] for i in range(active))
    tail = plan.select_rows(indices)
    for shape in _progress_shapes(tail, width):
        yield tail.at_progress(shape["generated_by_row"]), dict(
            shape, active_rows=indices, active_requests=active,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reference", type=Path, help="Archived HF-reference protocol")
    inputs.add_argument("--single-pass-cohort", type=Path, help="Frozen input-only cohort")
    parser.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-progress-shapes", action="store_true",
                        help="Also verify exact start/midpoint/skewed/final routes in each frozen batch")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if args.mixed64_plan and args.single_pass_cohort is None:
        parser.error("A mixed-batch timing plan requires the input-only cohort")
    batch, width = 64, 8
    if args.single_pass_cohort is not None:
        config, checkpoint, panels = read_single_pass_batches(
            args.assets, args.single_pass_cohort, batch, mixed64_plan=args.mixed64_plan,
        )
        provenance = dict(
            protocol=paired64.PROTOCOL, canonical_sha256=config["canonical"]["sha256"],
            independent_cohort_sha256=config["independent_cohort_sha256"],
            timing_slots_sha256={name: digest(cases) for name, cases, _ in panels},
        )
        if args.mixed64_plan is not None:
            provenance["mixed64_plan_sha256"] = args.mixed64_plan[1]
    else:
        config, checkpoint, reference_hash, panels = read_frozen_batches(args.assets, args.reference, batch)
        provenance = dict(independent_reference_sha256=reference_hash)
    cells = {name: [bounds([records[key][0] for key in case], config["tokens"] - 1, width, case)
                    for case in cases] for name, cases, records in panels}
    progress = {}
    if args.include_progress_shapes:
        progress["progress_shapes_by_panel"] = {
            name: [dict(case_sha256=digest(case), shapes=list(progress_shapes(
                [records[key][0] for key in case], config["tokens"] - 1, width,
                share_identical_prompts=name == "historical"))) for case in cases]
            for name, cases, records in panels
        }
    write_json(args.output, dict(kind="huginn_frozen_ragged_kv_plan", diagnostic_only=True, batch=batch,
                                 width=width, tokens=config["tokens"], depth=HUGINN_DEPTH,
                                 matrix_sha256=sha256_file(CONFIG), checkpoint_sha256=checkpoint,
                                 cells=cells, **provenance, **progress))


if __name__ == "__main__":
    main()
