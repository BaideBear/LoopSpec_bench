"""Audit original-card Huginn RMSNorm replay tensors, including negative outcomes."""
import argparse
from hashlib import sha256
from pathlib import Path

from bench.common import decode_json_bytes, project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.matrix import CONFIG
from scripts.replay_huginn_drift import witness_planner
from scripts.summarize_a800_attributed_drift import inspect_norm_report


def audit_reports(paths, plan, records):
    results = []
    seen = set()
    for path in paths:
        raw = path.read_bytes()
        report = decode_json_bytes(path, raw)
        witness = plan(witness_id=report["plan"]["witness_id"])
        sidecar = path.with_suffix(".logits.safetensors").read_bytes()
        result = inspect_norm_report(report, sidecar, witness, records)
        key = (result["witness_id"], result["operator"], result.get("loop"), result.get("block"))
        if key in seen:
            raise ValueError("Provide one replay per witness and RMSNorm site")
        seen.add(key)
        results.append(dict(result, report_sha256=sha256(raw).hexdigest(), report_path=str(path)))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--timing", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--report", type=Path, action="append", required=True)
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new audit output path")
    try:
        raw = args.timing.read_bytes()
        timing = decode_json_bytes(args.timing, raw)
        if timing["setup"]["model"] != "huginn-3.5b":
            raise ValueError("Expected a Huginn timing archive")
        config = read_json(CONFIG)
        cases, records = load_cell(config, timing["setup"], args.assets, args.reference)
        timing_sha256 = sha256(raw).hexdigest()
        plan = witness_planner(timing, timing_sha256, cases, records, config)
        results = audit_reports([p.resolve() for p in args.report], plan, records)
        write_json(args.output, dict(kind="huginn_norm_replay_audit", schema_version=1, diagnostic_only=True,
                                     timing_sha256=timing_sha256, results=results))
    except (KeyError, OSError, TypeError, ValueError) as error:
        cli.exit(2, f"RMSNorm audit rejected an artifact: {error}\n")


if __name__ == "__main__":
    main()
