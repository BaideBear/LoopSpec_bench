"""Compare audited historical shared-AR outputs across external batch sizes."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from bench.common import decode_json_bytes, digest, project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.matrix import CONFIG
from scripts.audit_a800_drift_collection import audit


def batch_protocol(setup):
    """Keep device, source, reference, and arithmetic fixed across batches."""
    return {
        **{k: v for k, v in setup.items()
           if k not in ("batch", "cases_sha256", "arena", "packloop_adaptive")},
        "arena": {k: v for k, v in setup["arena"].items()
                  if k not in ("mapping_rows", "logical_kv_slots")},
        "packloop_adaptive": {k: v for k, v in setup.get("packloop_adaptive", {}).items()
                              if k != "calibration_sha256"},
    }


def indexed(timing):
    groups = defaultdict(dict)
    for pair in timing["pairs"]:
        case = tuple(pair["samples"])
        if not case or any(sample != case[0] for sample in case):
            raise ValueError("Historical A800 pairs must repeat one frozen prompt across the batch")
        sample = case[0]
        group = groups[sample]
        marker = pair["method"], pair["repeat"]
        if marker in group:
            raise ValueError("Duplicate historical A800 timing pair")
        rows = [
            dict(input_sha256=row["input_sha256"], output_sha256=row["output_sha256"], first_hf_difference=diff)
            for row, diff in zip(pair["arms"]["ar"]["requests"], pair["drift_evidence"]["hf"]["ar"], strict=True)
        ]
        if len(rows) != timing["setup"]["batch"]:
            raise ValueError("Historical timing does not cover its full external batch")
        group[marker] = rows, pair["shared_ar_match"]
    return groups


def compare_audited(timings):
    """Produce a diagnostic, never a batch-size-only causal or kernel claim."""
    setups = [t["setup"] for t in timings]
    batches = [s["batch"] for s in setups]
    if (len(set(batches)) != len(timings) or len(batches) < 2
            or any(s["workload"] != "historical" for s in setups)
            or any(batch_protocol(s) != batch_protocol(setups[0]) for s in setups[1:])):
        raise ValueError("Select distinct batch sizes on the same historical A800 AR execution protocol")
    by_batch = dict(sorted(zip(batches, map(indexed, timings), strict=True)))
    samples = sorted(set().union(*(g.keys() for g in by_batch.values())))
    counts, rows = Counter(), []
    for sample in samples:
        trace, by_output, input_hashes = [], {}, set()
        for batch, groups in by_batch.items():
            if sample not in groups:
                continue
            pairs = groups[sample]
            outputs = {}
            vectors = set()
            nonuniform_pairs = 0
            for request_rows, _ in pairs.values():
                vector = tuple(row["output_sha256"] for row in request_rows)
                vectors.add(vector)
                nonuniform_pairs += len(set(vector)) > 1
                for row in request_rows:
                    input_hashes.add(row["input_sha256"])
                    sha, diff = row["output_sha256"], row["first_hf_difference"]
                    if by_output.setdefault(sha, diff) != diff:
                        raise ValueError(f"Same AR output has conflicting HF evidence for {sample}")
                    outputs[sha] = outputs.get(sha, 0) + 1
            trace.append(dict(batch=batch, pairs=len(pairs), rows=batch * len(pairs),
                              method_disagreements=sum(not match for _, match in pairs.values()),
                              distinct_ar_batch_outputs=len(vectors), pairs_with_nonuniform_ar_rows=nonuniform_pairs,
                              output_row_counts=dict(sorted(outputs.items()))))
        if len(input_hashes) != 1:
            raise ValueError(f"Same historical sample has different inputs: {sample}")
        state = (
            "uncompared" if len(trace) < 2 else
            "multiple_ar_outputs" if len(by_output) > 1 else
            "same_hf_match" if next(iter(by_output.values())) is None else "same_hf_drift"
        )
        counts[state] += 1
        rows.append(dict(sample=sample, input_sha256=input_hashes.pop(), state=state,
                         present_in_all_batches=len(trace) == len(batches),
                         first_hf_difference_by_output=dict(sorted(by_output.items())), observations=trace))
    return dict(counts=dict(counts), samples=rows, protocol_sha256=digest(batch_protocol(setups[0])),
                model=setups[0]["model"], draft=setups[0]["draft"], gpu_uuid=setups[0]["gpu_uuid"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--timing", type=Path, action="append", required=True)
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new diagnostic output")
    config = read_json(CONFIG)
    timings, sources = [], []
    try:
        for path in args.timing:
            raw = path.read_bytes()
            timing = decode_json_bytes(path, raw)
            setup = timing["setup"]
            if setup["workload"] != "historical":
                raise ValueError("Expected a historical timing archive")
            cases, records = load_cell(config, setup, args.assets, None)
            audited = audit(timing, cases, records, config["speculative_methods"], config["datasets"])
            sources.append(dict(batch=setup["batch"], path=str(path), timing_sha256=sha256(raw).hexdigest(),
                                status=audited["timing_status"], observed_pairs=audited["observed_pairs"],
                                completed_cases=audited["completed_cases"], arena=setup["arena"]))
            timings.append(timing)
        result = compare_audited(timings)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"Historical A800 comparison rejected an artifact: {exc}\n")
    write_json(args.output, dict(kind="a800_historical_ar_batch_comparison", schema_version=1,
                                 diagnostic_only=True, kernel_attributed=False,
                                 inputs=sorted(sources, key=lambda s: s["batch"]), **result))


if __name__ == "__main__":
    main()
