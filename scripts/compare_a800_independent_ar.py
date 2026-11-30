"""Align two audited independent AR preflights by canonical sample rather than batch position."""
import argparse
from collections import Counter
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.acceptance import SCHEMA_VERSION
from bench.recurrent.benchmark import correctness_methods
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_shared_a800 import A800, PREFLIGHT, _execution_source, _profile, _verified_checks


PROTOCOL = (
    "model", "model_manifest_sha256", "backend_manifest_sha256", "dtype", "target_depth", "draft",
    "deterministic", "context", "seed", "initial_state", "tokens", "runtime", "backend",
    "matrix_sha256", "canonical", "reference_sha256", "reference_job_sha256", "cohort_sha256",
    "ouro_checkpoint_rmsnorm_sha256", "coda_depths", "comparison", "method_coda_depths",
)


def indexed_requests(report):
    rows = {}
    setup = report["setup"]
    for group in report["cases"]:
        ar = group["arms"]["ar"]
        if not ar["full_batch"] or ar["max_forward_requests"] != setup["batch"]:
            raise ValueError("AR preflight did not actually execute its full external batch")
        for sample, row in zip(group["samples"], ar["requests"], strict=True):
            if sample in rows or row["output_tokens"] != setup["tokens"]:
                raise ValueError("Independent AR preflight repeated a sample or changed its token budget")
            rows[sample] = (row, group["samples"])
    return rows


def compare(left, right):
    a, b = left["setup"], right["setup"]
    different = [key for key in PROTOCOL if a.get(key) != b.get(key)]
    if different or a["batch"] == b["batch"] or _profile(a) != _profile(b):
        raise ValueError(f"Expected the same independent AR protocol at distinct batch sizes; differences={different}")
    sources = [_execution_source(setup) for setup in (a, b)]
    va, vb = map(indexed_requests, (left, right))
    if not va or va.keys() != vb.keys():
        raise ValueError("Independent panels must contain the same canonical samples")

    totals, datasets, differences = Counter(), {}, []
    for sample in sorted(va):
        (ra, ga), (rb, gb) = va[sample], vb[sample]
        if ra["input_sha256"] != rb["input_sha256"]:
            raise ValueError(f"Input differs for {sample}")
        da, db = (r["first_hf_ar_difference"] for r in (ra, rb))
        same_output = ra["output_sha256"] == rb["output_sha256"]
        same_first = da is not None and da == db
        if same_output and da != db:
            raise ValueError(f"Same output has different first disagreements for {sample}")
        state = ("both_exact" if da is None and db is None else "left_only_differs" if db is None
                 else "right_only_differs" if da is None else "both_differ")
        measures = [state]
        if same_output:
            measures.append("same_output")
        if same_first:
            measures.append("same_first_difference")
        totals.update(measures)
        datasets.setdefault(sample.rsplit(":", 1)[0], Counter()).update(measures)
        if state != "both_exact":
            differences.append(dict(sample=sample, input_sha256=ra["input_sha256"], state=state,
                                    same_complete_output=same_output, same_first_difference=same_first,
                                    left=dict(group=ga, first_difference=da, output_sha256=ra["output_sha256"]),
                                    right=dict(group=gb, first_difference=db, output_sha256=rb["output_sha256"])))
    differences.sort(key=lambda row: (
        not row["same_first_difference"],
        min(item["index"] for item in (row["left"]["first_difference"], row["right"]["first_difference"])
            if item is not None),
        row["sample"],
    ))
    code_a, code_b = a["code_sha256"], b["code_sha256"]
    changed = sorted(name for name in code_a.keys() | code_b.keys() if code_a.get(name) != code_b.get(name))
    return dict(model=a["model"], profile=_profile(a), requests=len(va), counts=dict(totals),
                by_dataset={key: dict(value) for key, value in datasets.items()}, differences=differences,
                runs=[dict(batch=s["batch"], gpu_uuid=s["gpu_uuid"], host=s["host"], arena=s["arena"],
                           execution_source=source) for s, source in zip((a, b), sources, strict=True)],
                changed_source_files=changed, same_execution_source=sources[0] == sources[1])


def check(report, config, assets, reference):
    setup = report["setup"]
    if (report["kind"] != PREFLIGHT or report["schema_version"] != SCHEMA_VERSION
            or report["status"] not in ("ok", "mismatch") or setup["mode"] != "ar_preflight"
            or setup["workload"] != "independent" or setup["gpu"] != A800 or setup["methods"] != []
            or setup["repeats"] != 1 or setup["hf_reference_role"] != "independent_token_reference"
            or setup["planned_methods"] != correctness_methods(config["speculative_methods"])):
        raise ValueError("Expected a terminal A800 independent shared AR preflight")
    cases, records = load_cell(config, dict(setup, repeats=config["repeats"]), assets, reference, ar_preflight=True)
    _verified_checks(report, setup, cases, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "reference", "left", "right"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=project_path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    left, right = read_json(args.left), read_json(args.right)
    config = read_json(CONFIG)
    for report in (left, right):
        check(report, config, args.assets, args.reference)
    report = compare(left, right)
    write_json(args.output, dict(schema="a800-independent-ar-batch-comparison-v1", diagnostic_only=True,
                                 left_sha256=sha256_file(args.left), right_sha256=sha256_file(args.right),
                                 **report))
    print(report["counts"], flush=True)


if __name__ == "__main__":
    main()
