"""Offline frontier: confidence-gated branching versus waiting for a deeper readout."""
import argparse
import gzip
import json
from pathlib import Path


def quantile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(q * len(ordered)) - 1))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in gzip.open(args.input, "rt")]
    report = {"kind": "huginn-branch-frontier-v1", "rows": len(rows), "policies": []}

    for depth in (4, 8, 16):
        subset = [r for r in rows if str(depth) in r["depths"] and "16" in r["depths"]]
        margins = [r["depths"][str(depth)]["margin"] for r in subset]
        switch_total = sum(r["depths"][str(depth)]["ids"][0] != r["target_token"] for r in subset)
        for q in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
            threshold = quantile(margins, q)
            branched = [r for r in subset if r["depths"][str(depth)]["margin"] <= threshold]
            for k in (2, 4):
                recovered = sum(
                    r["target_token"] in r["depths"][str(depth)]["ids"][:k]
                    for r in branched
                    if r["depths"][str(depth)]["ids"][0] != r["target_token"]
                )
                extra = len(branched) * (k - 1)
                base_correct = sum(r["depths"][str(depth)]["ids"][0] == r["target_token"]
                                   for r in subset)
                report["policies"].append(dict(
                    kind="branch", depth=depth, k=k, quantile=q, threshold=threshold,
                    branched_fraction=len(branched) / len(subset),
                    switch_recovered=recovered,
                    switch_recovery=recovered / switch_total if switch_total else None,
                    extra_candidates_per_position=extra / len(subset),
                    lifetime_candidate_loops_per_position=extra * (32 - depth) / len(subset),
                    accuracy=(base_correct + recovered) / len(subset),
                    recovered_per_extra=recovered / extra if extra else None,
                ))
        # Waiting: spend (target-depth) more loops only on low-margin rows.
        for target in (16, 24):
            for q in (0.1, 0.2, 0.3, 0.5, 1.0):
                threshold = quantile(margins, q)
                branched = [r for r in subset if r["depths"][str(depth)]["margin"] <= threshold]
                correct = 0
                fixed = broken = 0
                for r in subset:
                    base_ok = r["depths"][str(depth)]["ids"][0] == r["target_token"]
                    if r["depths"][str(depth)]["margin"] <= threshold:
                        use_ok = r["depths"][str(target)]["ids"][0] == r["target_token"]
                    else:
                        use_ok = base_ok
                    correct += use_ok
                    if not base_ok and use_ok:
                        fixed += 1
                    if base_ok and not use_ok:
                        broken += 1
                report["policies"].append(dict(
                    kind="wait", depth=depth, target=target, quantile=q, threshold=threshold,
                    branched_fraction=len(branched) / len(subset),
                    accuracy=correct / len(subset),
                    switch_fixed=fixed, switch_broken=broken,
                    extra_loops_per_position=len(branched) * (target - depth) / len(subset),
                ))
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    for p in report["policies"]:
        if p["kind"] == "branch":
            print("branch", p["depth"], p["k"], p["quantile"],
                  "extra", round(p["extra_candidates_per_position"], 3),
                  "recovery", None if p["switch_recovery"] is None else round(p["switch_recovery"], 3),
                  "eff", None if p["recovered_per_extra"] is None else round(p["recovered_per_extra"], 3))
        else:
            print("wait", p["depth"], p["target"], p["quantile"],
                  "extra", round(p["extra_loops_per_position"], 3),
                  "acc", round(p["accuracy"], 4),
                  "fixed/broken", p["switch_fixed"], p["switch_broken"])


if __name__ == "__main__":
    main()
