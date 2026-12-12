"""Plot measured timelines. The input is never synthesized or smoothed."""

from pathlib import Path
import json
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
NAMES = [
    ("physical", "Uniform, finish in step", "#979fba", "o"),
    ("physical_spread", "Defer, shallow cap 512", "#c75e30", "^"),
    ("physical_buffer", "Defer, first shallow cap 544", "#007b70", "s"),
]
fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
fig.subplots_adjust(left=0.083, right=0.973, bottom=0.16, top=0.76, hspace=0.24, wspace=0.16)
fig.text(
    0.055,
    0.92,
    "When does carrying prompt state prevent a slow verification step?",
    weight="bold",
    fontsize=17,
    color="#192f49",
)
for col, number in enumerate((11, 12)):
    d = json.loads((ROOT / "evidence" / f"long{number}.json").read_text())
    a, b = axes[0, col], axes[1, col]
    a.set_title(
        f"GSM8K offset {d['config']['offset']}    /    {d['results']['physical']['diagnostics']['committed']:,} decode tokens",
        fontsize=11,
        loc="left",
    )
    for tag, name, c, marker in NAMES:
        item = d["results"][tag]
        rows = item["diagnostics"]["decisions"]
        steps = range(1, len(rows) + 1)
        delay = [median(times) for times in zip(*(s["ms"] for s in item["samples"]))]
        a.plot(steps, delay, marker=marker, color=c, markersize=4, lw=1.8, label=name)
        b.plot(
            steps,
            [r["ready"] - r["done"] for r in rows],
            marker=marker,
            color=c,
            markersize=4,
            lw=1.8,
        )
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#d9dee4")
        ax.tick_params(length=0, labelsize=9, pad=6)
        ax.grid(axis="y", color="#e3e8ec", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks(list(steps))
    b.set_xlabel("Verification round", fontsize=10)
for row in (0, 1):
    lo = min(a.get_ylim()[0] for a in axes[row])
    hi = max(a.get_ylim()[1] for a in axes[row])
    for ax in axes[row]:
        ax.set_ylim(lo, hi)
axes[0, 0].set_ylabel("Step time (ms)")
axes[1, 0].set_ylabel("R8 rows awaiting R32")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    ncol=3,
    loc="upper left",
    bbox_to_anchor=(0.045, 0.9),
    frameon=False,
    fontsize=10,
)
fig.text(
    0.055,
    0.029,
    "Huginn on one H800 PCIe   /   18 streams + 2,676 prompt tokens   /   pointwise medians of three replays   /   no client-side latency",
    size=9,
    color="#56687f",
)
fig.savefig(ROOT / "timeline.png", dpi=150, facecolor="white")
