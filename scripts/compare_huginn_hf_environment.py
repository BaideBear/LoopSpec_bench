"""Align historical Huginn witnesses against two independent HF environments."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from bench.common import decode_json_bytes, digest, project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.benchmark import token_difference
from bench.recurrent.matrix import CONFIG
from scripts.audit_a800_drift_collection import audit
from scripts.audit_shared_a800 import _verify_drift_pipeline


def load(path):
    raw = path.read_bytes()
    return decode_json_bytes(path, raw), sha256(raw).hexdigest()


def compare(checked, setup, records, original, current):
    """Classify per-row token agreement only when the causal prefixes match."""
    expected = {field: setup[field] for field in (
        "model", "dtype", "seed", "initial_state", "tokens", "host", "gpu_uuid", "model_manifest_sha256",
    )}
    expected.update(total_depth=setup["target_depth"], max_context_tokens=setup["context"],
                    input_sha256=digest({key: prompt for key, (prompt, _) in records.items()}),
                    frozen_sha256=digest({key: target for key, (_, target) in records.items()}))
    for report in (original, current):
        if ((report["kind"], report["status"], report["diagnostic_only"]) != (
                "huginn-historical-hf-environment-control-v1", "ok", True,
        ) or any(report["setup"].get(k) != v for k, v in expected.items())
                or report["records"].keys() != records.keys()):
            raise ValueError("HF control differs from the frozen historical panel or physical GPU")
        for sample, (prompt, target) in records.items():
            row = report["records"][sample]
            if (row["input_sha256"] != digest(prompt) or len(row["tokens"]) != len(target)
                    or any(type(t) is not int or t < 0 for t in row["tokens"])):
                raise ValueError(f"HF input or output budget differs for {sample}")
    if (original["setup"] != current["setup"] or original["runtime"] == current["runtime"]
            or any(tuple(original["records"][key]["tokens"]) != target for key, (_, target) in records.items())
            or any(current["runtime"][k] != setup["runtime"][k] for k in ("torch", "transformers"))):
        raise ValueError("Expected frozen HF reproduction and an HF control matching the shared runtime versions")

    rows, counts = [], Counter()
    sequences = {key: tuple(row["tokens"]) for key, row in current["records"].items()}
    for witness in checked["attribution_worklist"]["pending"]:
        if witness["comparison"] != "shared_ar_vs_hf":
            continue
        difference, row = witness["difference"], witness["request_row"]
        sample = witness["samples"][row]
        index = difference["index"]
        frozen, new = records[sample][1], sequences[sample]
        token = new[index] if new[:index] == frozen[:index] else None
        outcome = ("current_hf_already_diverged" if token is None else
                   "current_hf_matches_shared_token" if token == difference["actual"] else
                   "current_hf_matches_frozen_token" if token == difference["expected"] else
                   "current_hf_selects_third_token")
        counts[outcome] += 1
        rows.append(dict(
            witness_id=witness["witness_id"], case_index=witness["case_index"], request_row=row, sample=sample,
            pairs=len(witness["pairs"]), difference=difference, current_hf_token_at_same_prefix=token, outcome=outcome,
            current_hf_vs_frozen=token_difference(new, frozen),
            full_current_hf_matches_row=(digest(new) == witness["ar_output_sha256"][row]),
        ))
    return dict(kind="huginn_hf_environment_comparison", schema_version=1, diagnostic_only=True,
                causally_attributed=False, hf_control_scope="single_request_outputs", cell=checked["cell"],
                timing_status=checked["timing_status"], observed_pairs=checked["observed_pairs"],
                expected_pairs=checked["expected_pairs"], execution_source_sha256=checked["execution_source_sha256"],
                gpu_uuid=setup["gpu_uuid"], original_runtime=original["runtime"], current_runtime=current["runtime"],
                witness_counts=dict(counts), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "old-hf", "new-hf"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pipeline", type=Path, help="Verify the terminal collection receipt")
    source.add_argument("--timing", type=Path, help="Read a frozen copy of a running checkpoint")
    parser.add_argument("--output", required=True, type=project_path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")

    path = args.pipeline / "drift-timing.json.gz" if args.pipeline else args.timing
    timing, timing_sha = load(path)
    setup = timing["setup"]
    if (setup["model"], setup["workload"]) != ("huginn-3.5b", "historical"):
        raise ValueError("Expected the historical Huginn workload")
    if args.pipeline:
        seal = _verify_drift_pipeline(args.pipeline, setup, timing["status"], timing_sha)
    elif timing["status"] == "running":
        seal = None
    else:
        raise ValueError("A terminal timing needs its pipeline receipt")
    config = read_json(CONFIG)
    cases, records = load_cell(config, setup, args.assets, None)
    checked = audit(timing, cases, records, config["speculative_methods"], config["datasets"])
    original, original_sha = load(args.old_hf)
    current, current_sha = load(args.new_hf)
    report = compare(checked, setup, records, original, current)
    write_json(args.output, dict(report, timing_sha256=timing_sha, old_hf_sha256=original_sha,
                                 new_hf_sha256=current_sha, pipeline=seal))
    print(f"{report['observed_pairs']}/{report['expected_pairs']} pairs: {report['witness_counts']}")


if __name__ == "__main__":
    main()
