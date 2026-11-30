"""Plan distinct-bank attention controls from the full frozen Huginn batches."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from bench.common import MODELS, digest, read_json, write_json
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

    def paths(self, row, loop, width):
        if not 0 <= row < len(self.prompt_paths) or not 0 <= loop < HUGINN_DEPTH or not 1 <= width <= self.max_width:
            raise ValueError("Ragged attention row outside the configured arena")
        offset = loop * self.capacity
        tail = self.private_paths[row]
        prefix = tuple(offset + slot for slot in self.prompt_paths[row]) + tuple(
            offset + slot for slot in tail[:self.generated]
        )
        writes = tuple(offset + slot for slot in tail[self.generated:self.generated + width])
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


def read_frozen_batches(assets, reference, batch):
    model = "huginn-3.5b"
    config = read_json(CONFIG)
    model_root = assets / "models" / MODELS[model]
    manifest = read_json(model_root / "benchmark_manifest.json")
    shape = read_json(model_root / "config.json")
    if (manifest["weights_verified"] is not True
            or (shape["num_key_value_heads"], shape["head_dim"], shape["n_layers_in_recurrent_block"]) != (55, 96, 4)):
        raise ValueError("Expected the verified Huginn-3.5B checkpoint")
    checkpoint = manifest["manifest_sha256"]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    batch, width = 64, 8
    config, checkpoint, reference_hash, panels = read_frozen_batches(args.assets, args.reference, batch)
    cells = {name: [bounds([records[key][0] for key in case], config["tokens"] - 1, width, case)
                    for case in cases] for name, cases, records in panels}
    write_json(args.output, dict(kind="huginn_frozen_ragged_kv_plan", diagnostic_only=True, batch=batch,
                                 width=width, tokens=config["tokens"], depth=HUGINN_DEPTH,
                                 matrix_sha256=sha256_file(CONFIG), checkpoint_sha256=checkpoint,
                                 independent_reference_sha256=reference_hash, cells=cells))


if __name__ == "__main__":
    main()
