"""Verify the same-card depth-eight Huginn control and render its results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT = Path(__file__).resolve().parent
receipt = read_json(ROOT/"b64.json.gz")
terminal = read_json(ROOT/"terminal.json")
manifest = read_json(ROOT/"launch-manifest.json")
assert (receipt["model"], receipt["batch"], receipt["baseline_draft_depth"]) == ("huginn-3.5b",64,8)
assert (terminal["model"],terminal["batch"],terminal["baseline_draft"],terminal["exit_code"],terminal["failure"]) == (
    "huginn-3.5b",64,8,0,None)
assert receipt["code_commit"] == manifest["code_commit"]
rows = audit(ROOT/"b64.json.gz")
with (ROOT/"metrics.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(rows)
(ROOT/"audit.json").write_text(json.dumps(dict(status="verified",arms=len(rows),all_outputs_match_shared_ar=True,
    scope="Single developer batch, Huginn depth-eight controls; not mixed64",
    sources={name:sha256_file(ROOT/name) for name in ("b64.json.gz","b64.log","terminal.json","launch-manifest.json")}
),indent=2)+"\n")
labels={"ar":"Shared AR", "wavefront":"WaveFront R8", "copyloop":"CopyLoop R8",
        "generate4singlelate_nosuffix":"R8 Top-1, no suffix, global N4",
        "generate4singlelate":"R8 Top-1, suffix, global N4"}
fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
bars=ax.barh([labels[r["arm"]] for r in rows],[r["speedup"] for r in rows],
             color=["#247b77" if r["arm"].startswith("generate") else "#7b8b9e" for r in rows])
ax.bar_label(bars,fmt="%.3fx",padding=4)
ax.axvline(1,color="#d87933",linestyle="--");ax.invert_yaxis()
ax.set_xlim(0,1.65);ax.set_xlabel("Throughput / same-card AR")
ax.set_title("Huginn-3.5B BF16 | B64 | 128 tokens/request\nDevelopment inputs, one timing per arm")
ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
fig.savefig(ROOT/"speedup.svg");fig.savefig(ROOT/"speedup.png",dpi=140);plt.close(fig)
