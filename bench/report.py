import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from .common import read_json, write_json


def reference_records(directory):
    indexed = {}
    if directory is None:
        return indexed
    for path in directory.glob("*.status.json"):
        status = read_json(path)
        if status["status"] != "ok" or status["job"]["method"] != "reference":
            continue
        for line in Path(status["job"]["output"]).read_text().splitlines():
            record = json.loads(line)
            key = record["model"], record["sample_id"], record["input_sha256"]
            indexed[key] = record["token_ids"][0]
    return indexed


def summarize(directory, reference=None):
    summaries = []
    references = reference_records(reference)
    statuses = [read_json(path) for path in sorted(directory.glob("*.status.json"))]
    observed = {status["job"]["id"] for status in statuses}
    if (directory / "plan.json").exists():
        statuses.extend({"job": job, "status": "pending", "reason": "No worker status yet"}
                        for job in read_json(directory / "plan.json") if job["id"] not in observed)
    for status in statuses:
        job = status["job"]
        if status["status"] != "ok":
            for dataset in job["datasets"]:
                summaries.append({"job_id": job["id"], "dataset": dataset, "method": job["method"],
                                  "model": job["model"], "draft_depth": job["draft_depth"],
                                  "batch_size": job["batch_size"], "mode": job["mode"],
                                  "status": status["status"], "reason": status.get("reason")})
            continue
        records = [json.loads(line) for line in Path(job["output"]).read_text().splitlines()]
        for dataset in job["datasets"]:
            selected = [record for record in records if record["dataset"] == dataset]
            baseline = {(record["sample_id"], record["repeat"]): record for record in selected if record["baseline"]}
            speculative = [record for record in selected if not record["baseline"]]
            mismatches = []
            reference_mismatches = []
            reference_checked = 0
            timings = defaultdict(list)
            baseline_timings = defaultdict(list)
            decode_timings = defaultdict(list)
            tokens = {}
            for record in speculative:
                key = record["sample_id"]
                timings[key].append(record["request_seconds"])
                tokens[key] = record["output_tokens"]
                if record.get("decode_seconds"):
                    decode_timings[key].append(record["decode_seconds"])
                comparison = baseline.get((key, record["repeat"]))
                if comparison:
                    baseline_timings[key].append(comparison["request_seconds"])
                    if comparison["token_ids"] != record["token_ids"]:
                        mismatches.append({"sample_id": key, "repeat": record["repeat"]})
                expected = references.get((record["model"], key, record["input_sha256"]))
                if expected is not None and len(expected) == len(record["token_ids"][0]):
                    reference_checked += 1
                    if any(row != expected for row in record["token_ids"]):
                        reference_mismatches.append({"sample_id": key, "repeat": record["repeat"]})
            seconds = sum(statistics.median(values) for values in timings.values())
            baseline_seconds = sum(statistics.median(values) for values in baseline_timings.values())
            item = {"job_id": job["id"], "dataset": dataset, "method": job["method"], "model": job["model"],
                    "draft_depth": job["draft_depth"], "batch_size": job["batch_size"], "mode": job["mode"],
                    "status": "correctness_failed" if mismatches or reference_mismatches else "ok", "unique_samples": len(timings),
                    "request_tokens_per_second": sum(tokens.values()) / seconds if seconds else None,
                    "paired_request_speedup": baseline_seconds / seconds if baseline_seconds and seconds else None,
                    "own_ar_checked": len(baseline) > 0, "mismatches": mismatches,
                    "reference_checked_requests": reference_checked,
                    "reference_total_requests": len(speculative),
                    "reference_mismatches": reference_mismatches,
                    "eligible_for_ranking": bool(speculative) and reference_checked == len(speculative)
                                            and not mismatches and not reference_mismatches,
                    "timing_scope": sorted({record["timing_scope"] for record in speculative}),
                    "peak_allocated_bytes": max((record["peak_allocated_bytes"] for record in speculative
                                                 if record["peak_allocated_bytes"] is not None), default=None),
                    "note": "Fixed-token diagnostic; replicated prompts per batch; no full-dataset accuracy claim."}
            if decode_timings and len(decode_timings) == len(timings):
                decode_seconds = sum(statistics.median(values) for values in decode_timings.values())
                item["decode_tokens_per_second"] = (sum(tokens.values()) - job["batch_size"] * len(tokens)) / decode_seconds
            summaries.append(item)
    return summaries, Counter(status["status"] for status in statuses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    summaries, counts = summarize(args.directory, args.reference)
    write_json(args.directory / "summary.json", {"job_status_counts": dict(counts), "results": summaries})
    lines = ["# Native runtime benchmark results", "", "Job status: " + json.dumps(dict(counts)), "",
             "Batch replicates each fixed prompt; these are fixed-token throughput diagnostics.", "",
             "Reference-verified rows alone qualify for ranking; timing scopes remain distinct.", "",
             "| Method | Model | Dataset | Depth | Batch | Mode | Status | Request tok/s | Own AR speedup | Reference |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in summaries:
        throughput = row.get("request_tokens_per_second")
        speedup = row.get("paired_request_speedup")
        reference_status = ("pass" if row.get("eligible_for_ranking") else
                            "mismatch" if row.get("reference_mismatches") else "unverified")
        lines.append(f"| {row['method']} | {row['model']} | {row['dataset']} | {row['draft_depth']} | "
                     f"{row['batch_size']} | {row['mode']} | {row['status']} | "
                     + (f"{throughput:.3f}" if throughput is not None else "—") + " | "
                     + (f"{speedup:.3f}" if speedup is not None else "—") + f" | {reference_status} |")
    (args.directory / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    main()
