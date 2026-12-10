"""Audit sustained request batching in complete, sealed A800 timing cells."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from bench.common import decode_json_bytes, project_path, read_json, write_json
from bench.recurrent.matrix import CONFIG
from scripts.audit_shared_a800 import CELL_FIELDS, PROFILES, audit


def arm_counts(arm, batch, *, ar_depth=None, tokens):
    """Recover request participation, not candidate width or GPU occupancy."""
    forwards = arm["recurrent_forwards"]
    mixed = arm["mixed_forwards"]
    requests = arm["requests"]
    steps = [r["loop_steps"] for r in requests]
    rows = [r["loop_rows"] for r in requests]
    total = arm["loop_steps"]
    if (len(requests) != batch
            or any(type(n) is not int for n in (
                forwards, mixed, total, arm["loop_rows"], arm["max_forward_requests"], arm["max_width"], *steps, *rows))
            or not 0 < forwards or not 0 <= mixed <= forwards
            or arm["max_forward_requests"] != batch or arm["max_width"] < batch
            or any(not 0 < s <= forwards or r < s for s, r in zip(steps, rows, strict=True))
            or (sum(steps), sum(rows)) != (total, arm["loop_rows"])):
        raise ValueError("Inconsistent recurrent forward or request counters")
    if batch == 1:
        if mixed or total != forwards:
            raise ValueError("Single-request arm has impossible participation")
        full_min = full_max = forwards
    elif batch == 2:
        if not mixed or total != forwards + mixed:
            raise ValueError("Batch-two arm has impossible participation")
        full_min = full_max = mixed
    else:
        # Every mixed forward has 2..B requests. Given their sum, bound the
        # number at B without assuming a distribution across sizes 3..B-1.
        extra = total - forwards
        full_min = max(1, extra - (batch - 2) * mixed)
        full_max = min(mixed, (extra - mixed) // (batch - 2))
        if full_min > full_max:
            raise ValueError("Mixed forwards cannot account for total participation")
    if ar_depth is not None:
        expected = ar_depth * (tokens - 1)
        if (forwards, full_min, full_max, arm["max_width"]) != (expected, expected, expected, batch) or any(
            (s, r) != (expected, expected) for s, r in zip(steps, rows, strict=True)
        ):
            raise ValueError("Shared AR did not run full depth with one lane per request in every forward")
    return dict(forwards=forwards, mixed_forwards=mixed, request_steps=total,
                full_forwards_lo=full_min, full_forwards_hi=full_max, lane_rows=arm["loop_rows"])


def summarize(timing):
    setup = timing["setup"]
    batch, depth, tokens = (setup[key] for key in ("batch", "target_depth", "tokens"))
    cohorts = defaultdict(list)
    for pair in timing["pairs"]:
        method = pair["method"]
        dataset = pair["samples"][0].split(":", 1)[0]
        for arm in ("ar", method):
            values = arm_counts(pair["arms"][arm], batch, ar_depth=depth if arm == "ar" else None, tokens=tokens)
            cohorts[method, dataset, arm].append(values)
    result = []
    for (method, dataset, arm), values in sorted(cohorts.items()):
        sums = {key: sum(row[key] for row in values) for key in values[0]}
        forwards = sums["forwards"]
        result.append(dict(method=method, dataset=dataset, arm="ar" if arm == "ar" else "method", pairs=len(values),
                           **sums, mean_requests_per_forward=sums["request_steps"] / forwards,
                           mean_candidate_rows_per_forward=sums["lane_rows"] / forwards,
                           full_forward_fraction_bounds=[sums[k] / forwards
                                                         for k in ("full_forwards_lo", "full_forwards_hi")]))
    return result


def check(config, assets, *, pipelines, references, profile):
    coverage = audit(config, assets, (), references, pipelines=pipelines, profile=profile)
    cells = []
    for cell in coverage["cells"]:
        if cell["status"] == "missing":
            continue
        if cell["status"] != "ok" or "pipeline" not in cell:
            raise ValueError("Batch execution audit requires a sealed strict timing pipeline")
        entry = cell["timing"]
        path = Path(entry["path"])
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Timing changed after acceptance audit")
        cells.append(dict(
            **{name: cell[name] for name in CELL_FIELDS}, gpu_uuid=cell["gpu_uuid"], timing=entry,
            execution_source_sha256=coverage["execution_source_by_model"][cell["model"]],
            pairs=cell["strict_pairs"], participation=summarize(decode_json_bytes(path, raw)),
        ))
    if not cells:
        raise ValueError("Provide at least one sealed strict timing pipeline")
    return dict(kind="a800_batch_execution_diagnostic", schema_version=1, diagnostic_only=True,
                attention_profile=profile, unit="recurrent_executor_forward", cells=cells)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--profile", choices=PROFILES, required=True)
    cli.add_argument("--pipeline", type=Path, action="append", required=True)
    cli.add_argument("--reference", type=Path, nargs=2, metavar=("MODEL", "HF_JSONL"), action="append", default=[])
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    config = read_json(CONFIG)
    references = {model: Path(path).resolve() for model, path in args.reference}
    if args.output.exists() or len(references) != len(args.reference) or references.keys() - config["models"].keys():
        cli.error("Choose a new output and at most one reference per configured model")
    result = check(config, args.assets, pipelines=args.pipeline, references=references, profile=args.profile)
    write_json(args.output, result)
    print(f"{len(result['cells'])} sealed cells, {sum(c['pairs'] for c in result['cells'])} strict pairs")


if __name__ == "__main__":
    main()
