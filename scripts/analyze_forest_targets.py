"""Freeze measured baseline envelopes for Forest research, without pooling runs."""
import csv
from collections import defaultdict
from pathlib import Path

from bench.common import ROOT, write_json
from bench.recurrent.matrix import sha256_file


def main():
    source = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202"
    output = ROOT / "docs/research/global_speculation_forest"
    performance = source / "fixed_batch_performance.csv"
    ablation = source / "loopfill_node_ablation.csv"
    rows = list(csv.DictReader(performance.open()))
    controls = list(csv.DictReader(ablation.open()))
    groups = defaultdict(list)
    for row in rows:
        if row["matched_cases"] != row["timed_cases"]:
            raise ValueError("Unverified baseline in the target table")
        groups[tuple(row[k] for k in ("model", "draft", "workload", "batch"))].append(row)
    table = []
    for key, members in groups.items():
        winner = max(members, key=lambda r: float(r["batch_speedup"]))
        n8 = next((r for r in controls if (r["model"], r["workload"], r["batch"], r["arm"])
                   == (key[0], key[2], key[3], "8")), None)
        record = dict(zip(("model", "draft", "workload", "batch"), key))
        record.update(best_method=winner["method"], target_speedup=winner["batch_speedup"],
                      best_tokens_per_second=winner["method_tokens_per_second"],
                      gpu_uuid=winner["gpu_uuid"], timing_sha256=winner["timing_sha256"],
                      packloop_cost_approximation=winner["packloop_cost_approximation"],
                      loopfill_n8_speedup=n8["speedup"] if n8 else None,
                      n8_gpu_uuid=n8["gpu_uuid"] if n8 else None,
                      ratio_gap_for_screening_only=(float(winner["batch_speedup"]) / float(n8["speedup"]) - 1)
                      if n8 and n8["status"] == "ok" else None)
        table.append(record)
    if len(table) != 84:
        raise ValueError("Expected all 84 fixed-batch target cells")
    with (output / "baseline_targets.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    write_json(output / "baseline_target_sources.json", dict(
        inputs={str(path.relative_to(ROOT)): sha256_file(path) for path in (performance, ablation)},
        frozen_plan_sha256=sha256_file(source / "frozen-plan.json.gz"),
        scope="84 original per-draft cells; normalized N8 gap is a screening estimate, not a paired comparison",
        warning="N8 and fixed matrix were separate experiments. Re-pair the contender and strongest controls "
                "on the same physical GPU and frozen inputs before claiming a win. Historical replicas "
                "offer no input-driven request heterogeneity.",
    ))


if __name__ == "__main__":
    main()
