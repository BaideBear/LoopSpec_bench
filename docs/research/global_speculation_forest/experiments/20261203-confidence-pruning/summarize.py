"""Derive allocation evidence and a standalone plot from audited probe receipts."""
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
rows = []
allocations = []
for batch in (1, 64):
    receipt = json.loads(gzip.decompress((ROOT / f"b{batch}.json.gz").read_bytes()))
    assert receipt["status"] == "complete"
    for name in receipt["order"]:
        arm = receipt["arms"][name]
        assert arm["status"] == "ok"
        timing = arm["timing"]
        forest = timing.get("forest")
        row = dict(batch=batch, arm=name, speedup=arm["speedup"],
                   rows_per_decode_token=timing["loop_rows_per_decoded_token"],
                   forwards=timing["recurrent_forwards"],
                   pruning_fraction=None, max_request_candidates=None)
        if forest:
            prune = forest["pruning"]
            row.update(pruning_fraction=prune["seconds"] / timing["batch_seconds"],
                       max_request_candidates=prune["max_request_candidates"])
            for event in prune["trace"]:
                for request_id, candidates in event["per_request"].items():
                    allocations.append(dict(batch=batch, arm=name, step=event["step"],
                                            request_id=request_id, candidates=candidates,
                                            budget=event["budget"], kept=event["kept"],
                                            cutoff=event["cutoff"]))
        rows.append(row)
with (ROOT / "allocations.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(allocations[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(allocations)
(ROOT / "summary.json").write_text(json.dumps(dict(
    scope="One development batch per B, once per arm; not mixed64 or a robust SOTA claim",
    rows=rows), indent=2) + "\n")

labels = {
    "loopfill16": "Original LoopFill N16", "loopfill8": "Original LoopFill N8",
    "loopcache1": "LoopCache M1", "prune8global05": "Global N8, cutoff .05",
}
for n in (4, 8, 16):
    labels[f"prune{n}local"] = f"Deferred local N{n}"
    labels[f"prune{n}global"] = f"Deferred global N{n}"
fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
for ax, batch in zip(axes, (1, 64)):
    panel = [r for r in rows if r["batch"] == batch and r["arm"] != "ar"]
    values = [r["speedup"] for r in panel]
    bars = ax.barh([labels[r["arm"]] for r in panel], values,
                  color=["#247b77" if "global" in r["arm"] else "#7b8b9e" for r in panel])
    ax.bar_label(bars, fmt="%.3fx", padding=4, fontsize=9)
    ax.axvline(1, color="#d87933", linestyle="--", label="Same-card AR")
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_title(f"Batch {batch}")
    ax.set_xlabel("End-to-end throughput / shared AR")
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
fig.suptitle("Draft-confidence pruning | Ouro-1.4B FP16 | A800\n"
             "Development inputs, 128 tokens/request, one timing per arm (no error bars)", fontsize=12)
fig.savefig(ROOT / "speedup.svg")
fig.savefig(ROOT / "speedup.png", dpi=140)
plt.close(fig)
