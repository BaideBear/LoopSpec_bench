"""Collect the two disjoint native benchmark queues, preserving their references."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from bench.common import project_path, read_json, write_json
from bench.report import reference_records, summarize, write_report


def token_difference(actual, expected):
    if actual == expected:
        return None
    index = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                 min(len(actual), len(expected)))
    return {"token_index_zero_based": index, "actual_length": len(actual), "expected_length": len(expected),
            "actual_token": actual[index] if index < len(actual) else None,
            "expected_token": expected[index] if index < len(expected) else None}


def collect(server_run="full_servers", output=None, native_wfd=False):
    base = root / "results/a800_20261125"
    rows = []
    counts = Counter()
    diagnostics = []
    groups = (("full", {"loopcache"}), ("full_wfd_torch", {"wfd"}),
              (server_run, {"loopspec", "copyloop"})) if native_wfd else (("full", None), (server_run, None))
    for phase, methods in groups:
        directory = base / phase / "main"
        reference = base / "full" / "reference" if native_wfd or server_run == phase == "full_servers_8192" else base / phase / "reference"
        phase_rows, phase_counts = summarize(directory, reference, methods)
        rows.extend(phase_rows)
        counts.update(phase_counts)
        refs = reference_records(reference)
        for path in directory.glob("*.status.json"):
            status = read_json(path)
            if methods is not None and status["job"]["method"] not in methods:
                continue
            if status["status"] != "ok":
                continue
            job = status["job"]
            records = [json.loads(line) for line in Path(job["output"]).read_text().splitlines()]
            baselines = {(r["sample_id"], r["repeat"]): r["token_ids"] for r in records if r["baseline"]}
            for record in records:
                if record["baseline"]:
                    continue
                own = baselines.get((record["sample_id"], record["repeat"]))
                expected = refs.get((record["model"], record["sample_id"], record["input_sha256"],
                                     record.get("model_manifest_sha256")))
                for batch, actual in enumerate(record["token_ids"]):
                    for label, tokens in (("own_ar", own[batch] if own else None), ("reference", expected)):
                        if tokens is None:
                            continue
                        difference = token_difference(actual, tokens)
                        if difference:
                            diagnostics.append({"job_id": job["id"], "dataset": record["dataset"],
                                "sample_id": record["sample_id"], "repeat": record["repeat"],
                                "batch_index": batch, "comparison": label, **difference})
    keys = [(row["job_id"], row["dataset"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("The input queues contain overlapping jobs")
    finished = sum(counts.values()) == 48 and all(key in {"ok", "unsupported", "failed", "timeout", "oom"} for key in counts)
    output = output or base / ("comparison_native" if native_wfd else "comparison")
    write_report(output, rows, counts, {"execution_finished": finished,
        "source_runs": [phase for phase, _ in groups], "expected_jobs": 48,
        "native_wfd": native_wfd,
        "correctness_counts": dict(Counter(row["status"] for row in rows))})
    write_json(output / "correctness_differences.json", diagnostics)
    print(json.dumps({"job_status_counts": dict(counts), "execution_finished": finished,
                      "eligible_result_rows": sum(bool(row.get("eligible_for_ranking")) for row in rows)}), flush=True)
    return finished


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--native-wfd", action="store_true")
    parser.add_argument("--server-run", choices=("full_servers", "full_servers_8192"), default="full_servers")
    parser.add_argument("--output", type=project_path)
    args = parser.parse_args()
    while True:
        finished = collect(args.server_run, args.output, args.native_wfd)
        if finished or not args.watch:
            break
        time.sleep(30)
