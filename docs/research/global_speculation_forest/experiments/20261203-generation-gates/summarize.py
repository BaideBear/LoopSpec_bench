"""Audit the fixed development cases and reconstruct generation-control charts."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT = Path(__file__).resolve().parent
CASES = [("ouro-1.4b", 1, ROOT / "b1.json.gz"), ("ouro-1.4b", 64, ROOT / "b64.json.gz"),
         ("ouro-2.6b", 64, ROOT / "crossmodel/ouro-2.6b.json.gz"),
         ("huginn-3.5b", 64, ROOT / "crossmodel/huginn-3.5b.json.gz")]
first, cross = [read_json(ROOT / p) for p in ("terminal.json", "crossmodel/terminal.json")]
assert {r["batch"] for r in first} == {1, 64}
assert {(r["model"], r["batch"]) for r in cross} == {("ouro-2.6b", 64), ("huginn-3.5b", 64)}
assert not any(r["exit_code"] or r["failure"] for r in first+cross)
manifest = read_json(ROOT / "crossmodel/launch-manifest.json")
records, actions = [], []
for model, batch, path in CASES:
    receipt = read_json(path)
    assert (receipt["model"], receipt["batch"], receipt["code_commit"]) == (model, batch, manifest["code_commit"])
    records.extend(dict(model=model, **r) for r in audit(path))
    for arm, result in receipt["arms"].items():
        forest = result["timing"].get("forest")
        if not forest:
            continue
        depths = {}
        for counts in forest["generation"].values():
            for depth, row in counts.items():
                depths.setdefault(depth, Counter()).update(row)
        for depth, row in sorted(depths.items(), key=lambda item:int(item[0])):
            actions.append(dict(model=model, batch=batch, arm=arm, depth=int(depth), **row))
for name, rows in (("all_metrics.csv", records), ("generation_actions.csv", actions)):
    with (ROOT / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
(ROOT / "all_audit.json").write_text(json.dumps(dict(
    status="verified", arms=len(records), all_outputs_match_shared_ar=True,
    scope="Development inputs only; the later two-model panel is a limited control, not a strongest-baseline verdict",
    sources={str(p.relative_to(ROOT)):sha256_file(p) for _,_,p in CASES},
    huginn_backend_manifest_sha256=manifest["huginn_backend_manifest_sha256"],
), indent=2)+"\n")

def label(name):
    labels={"loopcache1":"LoopCache M1", "loopfill8":"Original LoopFill N8",
            "loopfill16":"Original LoopFill N16", "prune4global":"Global pruning N4",
            "prune16global":"Global pruning N16"}
    for n in (4,16):
        for suffix,text in (("single","Top-1"),("margin","Margin fork"),("marginlocal","Margin, local budget"),
                            ("wait","Wait gate"),("joint","Margin + Wait"),("late","Late Top-2"),
                            ("singlelate","Late Top-1")):
            labels[f"generate{n}{suffix}"]=f"{text}, N{n}"
    return labels[name]

fig, axes=plt.subplots(2,2,figsize=(15,12),layout="constrained")
for ax,(model,batch,_) in zip(axes.flat,CASES):
    rows=[r for r in records if (r["model"],r["batch"])==(model,batch) and r["arm"]!="ar"]
    bars=ax.barh([label(r["arm"]) for r in rows],[r["speedup"] for r in rows],
                 color=["#247b77" if r["arm"].startswith("generate") else "#7b8b9e" for r in rows])
    ax.bar_label(bars,fmt="%.3fx",padding=4,fontsize=9,
                 bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=.4))
    ax.axvline(1,color="#d87933",linestyle="--")
    ax.invert_yaxis()
    ax.set_xlim(0,max(r["speedup"] for r in rows)*1.2)
    ax.set_title(f"{model}, B={batch}")
    ax.set_xlabel("Throughput / same-card AR")
    ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
fig.suptitle("Candidate-generation gates | A800 | 128 tokens/request\n"
             "Once per arm, handwritten development inputs, no mixed64 claim",fontsize=13)
fig.savefig(ROOT/"speedup.svg")
fig.savefig(ROOT/"speedup.png",dpi=130)
plt.close(fig)
