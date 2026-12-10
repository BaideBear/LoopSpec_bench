"""Budget the frozen matrix's inference and calibration KV pools without CUDA."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from bench.common import MODELS, ROOT, digest, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import arena_geometry, correctness_methods, method_prefills
from bench.recurrent.matrix import (
    CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE, OURO_DEPTH, historical_records, independent_batches,
    load_reference, planned_cells, sha256_file, verify_reference_job,
)
from bench.recurrent.sglang_compact_kv import HuginnKVLayout, layer_kv_bytes
from scripts.run_shared_a800_cell import (
    CALIBRATION_BLOCK, CALIBRATION_CONTEXTS, CALIBRATION_WIDTHS, context_bounds,
    frozen_calibration_context_cap, query_gpu, query_gpu_capacity, verify_independent_reference,
)


def physical_layout(shape, layers, *, depth, slots, compact_codas=None):
    heads, dim = (shape[k] for k in ("num_key_value_heads", "head_dim"))
    if any(type(v) is not int or v < 1 for v in (heads, dim, depth, slots, *layers)):
        raise ValueError("Invalid checkpoint KV geometry")
    physical = depth * slots
    if compact_codas is None:
        sizes = (physical,) * sum(layers)
    else:
        pre, recurrent, post = layers
        layout = HuginnKVLayout(depth, slots, tuple(compact_codas))
        sizes = (slots,) * pre + (physical,) * recurrent + (slots * len(layout.coda_depths),) * post
    return dict(logical_slots=slots, physical_slot_domain=physical,
                kv_bytes=layer_kv_bytes(sizes, heads=heads, key_dim=dim, value_dim=dim, element_bytes=2))


def cell_budget(cell, config, shape, cases, records, gpu_bytes, *, share_prompt_kv=None):
    model, panel, batch, draft = (cell[key] for key in ("model", "workload", "batch", "draft"))
    huginn = model == "huginn-3.5b"
    depth = HUGINN_DEPTH if huginn else OURO_DEPTH
    layers = ((shape["n_layers_in_prelude"], shape["n_layers_in_recurrent_block"], shape["n_layers_in_coda"])
              if huginn else (shape["num_hidden_layers"],))
    can_share_prompt = huginn and panel == "historical"
    share_prompt = can_share_prompt if share_prompt_kv is None else share_prompt_kv
    if share_prompt and not can_share_prompt:
        raise ValueError("Prompt KV sharing is only supported for historical Huginn")
    methods = correctness_methods(config["speculative_methods"])
    tokens = config["tokens"]
    rows, slots = arena_geometry(cases, records, batch=batch, depth=depth, draft=draft, tokens=tokens,
                                 methods=methods, loopfill_nodes=16, share_prompt_kv=share_prompt)
    prefill = method_prefills(methods, draft, depth, tokens) if huginn else {}
    codas = sorted({depth} | {d for p in prefill.values() for d in p.stored_readout_depths}) if huginn else None
    runtime = dict(physical_layout(shape, layers, depth=depth, slots=slots, compact_codas=codas),
                   mapping_rows=rows, shared_prompt_kv=share_prompt, coda_depths=codas)
    width = max(*CALIBRATION_WIDTHS, CALIBRATION_BLOCK)
    cap = frozen_calibration_context_cap(context_bounds(records, tokens), None)

    def calibration(b, context):
        # The generated calibration only uses the target coda, unlike inference.
        geometry = physical_layout(shape, layers, depth=depth, slots=b * (context + width),
                                   compact_codas=(depth,) if huginn else None)
        return dict(geometry, mapping_rows=b * depth * width, batch=b, context=context)

    bounded = calibration(batch, cap)
    default = calibration(max(config["batch_sizes"]), CALIBRATION_CONTEXTS[-1])
    for phase in (runtime, bounded, default):
        phase["kv_fills_or_exceeds_device"] = phase["kv_bytes"] >= gpu_bytes
    return dict(cell, cases=len(cases), runtime=runtime,
                generate_with_saved_width=bounded, generate_without_saved_width=default)


def provenance_report(gpu_bytes, *, single_pass=False):
    files = [
        "bench/recurrent/benchmark.py", "bench/recurrent/packloop_calibrate.py",
        "scripts/run_shared_a800_cell.py",
    ]
    if single_pass:
        files.append("bench/recurrent/paired64.py")
    return dict(kind="shared_a800_single_pass_capacity_plan" if single_pass else "shared_a800_capacity_plan",
                schema_version=1, diagnostic_only=True,
                scope="KV payload only; excludes weights, mapping, activations and workspace",
                matrix_sha256=sha256_file(CONFIG), commit=git_revision(ROOT), gpu_capacity_bytes=gpu_bytes,
                source_sha256={name: sha256_file(ROOT / name) for name in files}
                | {"scripts/plan_shared_a800_capacity.py": sha256_file(Path(__file__))})


def build_single_pass_plan(config, assets, cohort, gpu_bytes):
    inputs = {
        str(assets / config["canonical"]["path"]): config["canonical"]["sha256"],
        str(cohort): config["independent_cohort_sha256"],
    }
    provenance, shapes = {}, {}
    for model in config["models"]:
        root = assets / "models" / MODELS[model]
        manifest = read_json(root / "benchmark_manifest.json")
        shape_path = root / "config.json"
        if manifest["weights_verified"] is not True:
            raise ValueError(f"Expected a verified checkpoint manifest for {model}")
        shapes[model] = read_json(shape_path)
        provenance[model] = dict(checkpoint_sha256=manifest["manifest_sha256"],
                                 config_sha256=sha256_file(shape_path))

    loaded, cells = {}, []
    for cell in planned_cells(config):
        model, panel, batch = (cell[key] for key in ("model", "workload", "batch"))
        key = (model, panel, batch)
        if key not in loaded:
            records, cases = paired64.load_cases(
                config, assets, cohort if panel == "independent" else None, model, panel, batch,
            )
            slots = paired64.execution_slots(cases, config["datasets"])
            loaded[key] = cases, records, len(slots), digest(slots)
        cases, records, timed_cases, schedule_sha = loaded[key]
        # The runner allocates against the full frozen panel before timing its selection.
        budget = cell_budget(cell, config, shapes[model], cases, records, gpu_bytes, share_prompt_kv=False)
        budget.update(timed_cases=timed_cases, timed_schedule_sha256=schedule_sha)
        if model == "huginn-3.5b" and panel == "historical":
            budget["runtime_with_prompt_kv_sharing"] = cell_budget(
                cell, config, shapes[model], cases, records, gpu_bytes, share_prompt_kv=True,
            )["runtime"]
        cells.append(budget)
    if inputs != {path: sha256_file(Path(path)) for path in inputs}:
        raise ValueError("Frozen inputs changed during capacity planning")
    return dict(provenance_report(gpu_bytes, single_pass=True), protocol=paired64.PROTOCOL,
                huginn_runtime_kv_layout="huginn_role_compact", inputs=inputs, provenance=provenance, cells=cells)


def build_plan(config, assets, references, gpu_bytes):
    model_inputs, provenance = {}, {}
    if references.keys() != config["models"].keys():
        raise ValueError("Provide one expanded reference for every matrix model")
    for model, reference in references.items():
        model_dir = assets / "models" / MODELS[model]
        manifest = read_json(model_dir / "benchmark_manifest.json")
        checkpoint = manifest["manifest_sha256"]
        shape_path = model_dir / "config.json"
        shape = read_json(shape_path)
        historical, _ = historical_records(config, assets, model, checkpoint)
        hashes = verify_independent_reference(SimpleNamespace(
            model=model, reference=reference, assets=assets, batch=max(config["batch_sizes"]),
        ), config)
        job = verify_reference_job(reference, model, config["models"][model]["dtype"], config["tokens"])
        expanded = load_reference(reference, model, checkpoint, config["tokens"], job_id=job["id"],
                                  initial_state=HUGINN_INITIAL_STATE if model == "huginn-3.5b" else None)
        if hashes != {path: sha256_file(Path(path)) for path in hashes}:
            raise ValueError(f"Expanded reference changed during planning: {model}")
        provenance[model] = dict(checkpoint_sha256=checkpoint, config_sha256=sha256_file(shape_path), reference=hashes)
        model_inputs[model] = shape, historical, expanded
    cells = []
    for cell in planned_cells(config):
        shape, historical, expanded = model_inputs[cell["model"]]
        b = cell["batch"]
        if cell["workload"] == "historical":
            cases, records = [(sample,) * b for sample in historical], historical
        else:
            cases = independent_batches(expanded, historical, config["datasets"],
                                        config["independent_samples_per_dataset"], b)
            records = expanded
        cells.append(cell_budget(cell, config, shape, cases, records, gpu_bytes))
    return dict(provenance_report(gpu_bytes), provenance=provenance, cells=cells)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cohort", type=Path, help="Frozen single-pass expanded inputs, no HF outputs")
    mode.add_argument("--reference", action="append", nargs=2, metavar=("MODEL", "HF_JSONL"),
                      help="Archived planning protocol; one reference per model")
    cli.add_argument("--gpu", type=int, choices=(4, 5, 6, 7), required=True)
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    refs = args.reference or []
    references = {model: Path(path).resolve() for model, path in refs}
    if len(references) != len(refs) or args.output.exists():
        cli.error("Provide distinct model references and a new output path")
    try:
        uuid, _, _ = query_gpu(args.gpu)
        config, assets, gpu_bytes = read_json(CONFIG), args.assets.resolve(), query_gpu_capacity(uuid)
        report = (build_single_pass_plan(config, assets, args.cohort.resolve(), gpu_bytes)
                  if args.cohort is not None else build_plan(config, assets, references, gpu_bytes))
        write_json(args.output, dict(report, gpu=args.gpu, gpu_uuid=uuid))
    except (KeyError, OSError, ValueError) as error:
        cli.exit(2, f"Capacity planning failed: {error}\n")


if __name__ == "__main__":
    main()
