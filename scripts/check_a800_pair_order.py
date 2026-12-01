"""Measure order sensitivity in strictly accepted A800 timing cells."""
import argparse
from collections import defaultdict
from hashlib import sha256
from math import expm1, log
from pathlib import Path
from statistics import mean, median

from bench.common import decode_json_bytes, project_path, read_json, write_json
from bench.recurrent.matrix import CONFIG
from scripts.audit_shared_a800 import CELL_FIELDS, PROFILES, audit


def contrasts(pairs, method, metric):
    """Compare AR-first vs method-first on log time, within one frozen case."""
    pairs = sorted(pairs, key=lambda p: p["repeat"])
    if (len(pairs) != 5 or any(
        p["repeat"] != i or p["order"] != (["ar", method] if i % 2 == 0 else [method, "ar"])
        for i, p in enumerate(pairs)
    )):
        raise ValueError("Order diagnostic requires five complete alternating repeats")
    ar, spec = ([log(p["arms"][arm][metric]) for p in pairs] for arm in ("ar", method))
    values = {"ar_seconds": ar, "method_seconds": spec,
              "paired_time_ratio": [a - b for a, b in zip(ar, spec, strict=True)]}
    # Each interior repetition is equally far in repeat index from both neighbors.
    return {
        name: dict(raw=mean(seq[::2]) - mean(seq[1::2]), detrended=mean(
            (-1) ** i * (seq[i] - mean((seq[i - 1], seq[i + 1]))) for i in range(1, 4)
        ))
        for name, seq in values.items()
    }


def summarize(timing):
    groups = defaultdict(list)
    for pair in timing["pairs"]:
        groups[(pair["method"], tuple(pair["samples"]))].append(pair)
    cohorts = defaultdict(list)
    for (method, case), pairs in groups.items():
        for metric in ("batch_seconds", "decode_seconds"):
            cohorts[method, case[0].split(":", 1)[0], metric].append((case, contrasts(pairs, method, metric)))
    result = []
    for (method, dataset, metric), rows in sorted(cohorts.items()):
        effects = {}
        for name in rows[0][1]:
            raw = [values[name]["raw"] for _, values in rows]
            adjusted = [values[name]["detrended"] for _, values in rows]
            worst = max(range(len(adjusted)), key=lambda i: abs(adjusted[i]))
            effects[name] = dict(median_raw_percent=100 * expm1(median(raw)),
                                 median_detrended_percent=100 * expm1(median(adjusted)),
                                 extreme_detrended_percent=100 * expm1(adjusted[worst]),
                                 extreme_case_first_sample=rows[worst][0][0])
        result.append(dict(method=method, dataset=dataset, scope=metric, cases=len(rows), effects=effects))
    return result


def check(config, assets, *, bundles, pipelines, references, profile):
    coverage = audit(config, assets, bundles, references, profile=profile, pipelines=pipelines)
    cells = []
    for cell in coverage["cells"]:
        if cell["status"] == "missing":
            continue
        if cell["status"] != "ok":
            raise ValueError("Order diagnostic requires strictly accepted complete cells")
        entry = cell["timing"]
        path = Path(entry["path"])
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Timing changed after acceptance audit")
        timing = decode_json_bytes(path, raw)
        cells.append(dict(
            **{name: cell[name] for name in CELL_FIELDS}, gpu_uuid=cell["gpu_uuid"], timing=entry,
            execution_source_sha256=coverage["execution_source_by_model"][cell["model"]],
            pairs=cell["strict_pairs"], comparisons=summarize(timing),
        ))
    if not cells:
        raise ValueError("Provide at least one strictly accepted complete cell")
    return dict(kind="a800_pair_order_diagnostic", schema_version=1, diagnostic_only=True,
                attention_profile=profile, order_contrast="AR-first divided by method-first",
                detrending_unit="repeat_index", cells=cells)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--profile", choices=PROFILES, required=True)
    cli.add_argument("--cell", action="append", nargs=2, type=Path, default=[], metavar=("CORRECTNESS", "TIMING"))
    cli.add_argument("--pipeline", action="append", type=Path, default=[])
    cli.add_argument("--reference", action="append", nargs=2, default=[], metavar=("MODEL", "HF_JSONL"))
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new diagnostic output path")
    config = read_json(CONFIG)
    references = {model: Path(path).resolve() for model, path in args.reference}
    if len(references) != len(args.reference) or references.keys() - config["models"].keys():
        cli.error("Use at most one independent reference per configured model")
    result = check(config, args.assets, bundles=args.cell, pipelines=args.pipeline,
                   references=references, profile=args.profile)
    write_json(args.output, result)
    print(f"{len(result['cells'])} cells, {sum(c['pairs'] for c in result['cells'])} strict pairs (diagnostic only)")


if __name__ == "__main__":
    main()
