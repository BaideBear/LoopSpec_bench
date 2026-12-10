"""Plot only existing matched-factor observations; never run inference."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "experiments/20261205-huginn-attribution-controls"


def main():
    path = STUDY / "factor-effects.csv"
    rows = [r for r in csv.DictReader(path.open()) if
            r["factor"] == "shared/separate" and r["control"] == "metadata/independent"]
    assert len(rows) == 6 and all(r["work_identical"] == "False" for r in rows)
    assert {(r["workload"], int(r["batch"])) for r in rows} == {
        (w, b) for w in ("historical", "independent") for b in (1, 8, 64)}
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for workload, color in (("independent", "#2869ad"), ("historical", "#c77625")):
        selected = sorted((r for r in rows if r["workload"] == workload), key=lambda r: int(r["batch"]))
        x = [int(r["batch"]) for r in selected]
        y = [float(r["ratio"]) for r in selected]
        ax.plot(x, y, "o-", color=color, label=workload)
        for a, b in zip(x, y):
            ax.annotate(f"{b:.4f}x", (a, b), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9, color=color)
    ax.axhline(1, color="#555", linestyle="--", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks((1, 8, 64), labels=("1", "8", "64"))
    ax.set_ylim(.94, 1.07)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Shared / separate coda throughput")
    ax.set_title("Coda context only: fixed metadata + per-request allocation")
    ax.grid(alpha=.2)
    ax.legend(loc="upper left")
    fig.text(.5, .015, "Six observed development groups; one timing/arm; no confidence intervals",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, 1))
    image = HERE / "coda-prefix-development.png"
    fig.savefig(image, dpi=160)
    plt.close(fig)
    audit = dict(source=str(path.relative_to(HERE.parent)),
        source_sha256=sha256(path.read_bytes()).hexdigest(),
        control="metadata/independent", factor="shared/separate",
        development_groups=6, formal_groups=0, new_inference_executions=0,
        observations=rows, image_sha256=sha256(image.read_bytes()).hexdigest())
    (HERE / "coda-prefix-factor-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(dict(development_groups=6, formal_groups=0, new_executions=0)))


if __name__ == "__main__":
    main()
