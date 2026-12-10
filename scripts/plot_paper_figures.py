"""Generate the paper figures from the measured numbers (no cluster access)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("docs/research/global_speculation_forest/paper_convergence_20261205/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = {"ar": "#888888", "two": "#D55E00", "one": "#0072B2", "cap": "#009E73", "neg": "#CC79A7"}

# Fig 1: static depth envelope, 512 output (B1 at mem .72, rest at .60)
b = [1, 4, 8, 16, 32, 64]
two = [212.61, 539.48, 627.66, 768.36, 840.50, 846.33]
one = [147.44, 433.58, 752.70, 797.07, 881.39, 900.38]
ar = [(1, 15.04), (8, 104.33), (32, 180.17), (64, 215.65)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(b, two, "o-", color=C["two"], label="LoopMax 2 blocks")
ax.plot(b, one, "s-", color=C["one"], label="LoopMax 1 block")
ax.plot([x for x, _ in ar], [y for _, y in ar], "^-", color=C["ar"], label="SGLang AR")
ax.set_xscale("log", base=2); ax.set_xticks(b); ax.set_xticklabels(b)
ax.set_xlabel("submitted batch size"); ax.set_ylabel("output tok/s (512 tokens)")
ax.set_title("Depth envelope: 2 blocks below B4, 1 block from B8")
ax.grid(alpha=.25); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig1_depth_envelope.svg"); fig.savefig(OUT / "fig1_depth_envelope.png", dpi=220)
plt.close(fig)

# Fig 2: adaptive cap vs static 2 blocks, 512 output, mem .72
bb = [8, 16, 32, 64]
cap = [756.0, 803.8, 931.4, 1004.15]
st2 = [646.35, 769.25, 874.25, 959.55]
x = np.arange(len(bb)); w = .36
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(x - w/2, st2, w, color=C["two"], label="static 2 blocks")
ax.bar(x + w/2, cap, w, color=C["cap"], label="n<=4 -> 2, else 1")
for i, (a, c) in enumerate(zip(st2, cap)):
    ax.text(i + w/2, c + 12, f"+{(c/a-1)*100:.1f}%", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(bb); ax.set_xlabel("submitted batch size")
ax.set_ylabel("output tok/s (512 tokens)"); ax.set_ylim(0, 1150)
ax.set_title("Load-priced depth recovers the high-load loss (mem 0.72)")
ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig2_adaptive_cap.svg"); fig.savefig(OUT / "fig2_adaptive_cap.png", dpi=220)
plt.close(fig)

# Fig 3: 128-output concurrency scaling -> saturation
sb = [8, 16, 24, 32, 48, 64]
tps = [397.15, 445.6, 505.75, 546.85, 529.25, 547.4]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(sb, tps, "o-", color=C["one"])
ax.axvspan(32, 64, color=C["one"], alpha=.08)
ax.text(48, 500, "saturated", ha="center", color=C["one"], fontsize=9)
ax.set_xlabel("submitted batch size"); ax.set_ylabel("output tok/s (128 tokens)")
ax.set_title("Throughput saturates at ~32 live lanes (128-output scan)")
ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "fig3_saturation.svg"); fig.savefig(OUT / "fig3_saturation.png", dpi=220)
plt.close(fig)

# Fig 4: negative space (relative change vs matched control)
names = ["per-request room", "cohort split", "width W=8", "compaction @23", "compaction @40"]
vals = [0.45, -3.4, -13.3, -1.0, 0.2]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
colors = [C["cap"] if v >= 0 else C["neg"] for v in vals]
ax.barh(names, vals, color=colors)
ax.axvline(0, color="black", lw=.8)
for i, v in enumerate(vals):
    ax.text(v + (0.4 if v >= 0 else -0.4), i, f"{v:+.1f}%", va="center",
            ha="left" if v >= 0 else "right", fontsize=9)
ax.set_xlim(-16, 4); ax.set_xlabel("throughput change vs matched control")
ax.set_title("Finer allocation does not pay at reachable lane counts")
ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "fig4_negative_space.svg"); fig.savefig(OUT / "fig4_negative_space.png", dpi=220)
plt.close(fig)
print("figures written to", OUT)
