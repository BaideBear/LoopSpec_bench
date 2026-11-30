"""Plot pooled speedups for the audited Ouro-1.4B historical depth-1 sweep."""
import argparse
import csv
from itertools import groupby, product
from math import isclose, isfinite
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import ROOT, read_json
from bench.recurrent.matrix import CONFIG, matrix_sha_matches, sha256_file
from scripts.audit_shared_a800 import _execution_source, _kv_regime, _profile


REPORTS = ROOT / "docs/benchmarks/shared_sglang_20261129"
HISTORICAL_CASES_PER_DATASET = 5
METHODS = {
    "wavefront": ("WaveFront", "#526a29", "o", "-"),
    "loopspec": ("LoopSpec single", "#175fa0", "s", "--"),
    "loopspec_dual": ("LoopSpec dual", "#175fa0", "X", "-"),
    "copyloop": ("CopyLoop", "#ac4633", "^", "-"),
    "loopcache1": ("LoopCache M1", "#6843a4", "D", "-"),
    "loopcache2": ("LoopCache M2", "#6843a4", "<", "--"),
    "loopcache3": ("LoopCache M3", "#6843a4", ">", ":"),
    "loopfill": ("LoopFill", "#aa5a0e", "P", "-"),
    "packloop": ("PackLoop packed", "#127c72", "v", "-"),
}
METRICS = (("batch", "tokens_per_second"), ("decode", "decode_tokens_per_second"))


def pool(rows, metric, field):
    # Each group in one cell produces the same token count. It cancels after summing times.
    times = {"ar": 0.0, "method": 0.0}
    for row in rows:
        perf = row["performance"]
        rates = {arm: perf["arms"][arm][field] for arm in times}
        if (not all(isfinite(value) and value > 0 for value in rates.values())
                or not isclose(rates["method"] / rates["ar"], perf["speedup"][metric]["value"])):
            raise ValueError("Throughput and paired speedup are inconsistent")
        for arm, rate in rates.items():
            times[arm] += row["cases"] / rate
    return times["ar"] / times["method"]


def load_batch(batch, config, directory=REPORTS):
    path = directory / f"native_ouro14_historical_b{batch}_summary.json"
    report = read_json(path)
    s = report["setup"]
    if ((report["kind"], report["status"], s["model"], s["draft"], s["batch"], s["workload"],
         s["dtype"], _profile(s), _kv_regime(s)) !=
            ("shared_a800_cell_summary", "ok", "ouro-1.4b", 1, batch, "historical",
             "float16", "native-packloop", dict(layout="rectangular", shared_prompt_kv=False))
            or (s["tokens"], s["repeats"], s["comparison"]) !=
            (config["tokens"], config["repeats"], config["comparison"])
            or not matrix_sha_matches(s["matrix_sha256"], s["model"], s["draft"])):
        raise ValueError(f"Not an eligible historical summary: {path}")
    rows = {(r["method"], r["dataset"]): r for r in report["results"]}
    cases = HISTORICAL_CASES_PER_DATASET
    pairs_per_row = cases * config["repeats"]
    expected = len(rows) * pairs_per_row
    if (len(rows) != len(report["results"]) or rows.keys() != set(product(METHODS, config["datasets"]))
            or any(report[k] != expected for k in ("expected_pairs", "observed_pairs", "strict_pairs"))
            or any(r["cases"] != cases or any(r[k] != pairs_per_row
                   for k in ("expected_pairs", "observed_pairs", "strict_pairs")) for r in rows.values())):
        raise ValueError(f"Incomplete pairing: {path}")
    result = {}
    for method in METHODS:
        inputs = [rows[method, dataset] for dataset in config["datasets"]]
        result[method] = {metric: pool(inputs, metric, rate) for metric, rate in METRICS}
    return dict(batch=batch, execution_source=_execution_source(s), summary_sha256=sha256_file(path), values=result)


def render(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.8, 6.2))
    fig.subplots_adjust(left=.08, right=.96, top=.77, bottom=.25, wspace=.15)
    fig.text(.08, .949, "Ouro-1.4B  |  Batch speedup", fontsize=24, weight="bold", color="#152332")
    fig.text(.08, .896, "NVIDIA A800  ·  FP16  ·  Draft depth 1  ·  Historical panel",
             fontsize=12, color="#425469")
    fig.text(.08, .85, "Pooled GSM8K, MATH-500 and HumanEval  |  Paired against shared full-depth SGLang AR",
             fontsize=10, color="#425469")
    batches = [item["batch"] for item in data]
    groups = [list(group) for _, group in groupby(data, key=lambda x: x["execution_source"])]
    values = [value for row in data for method in row["values"].values() for value in method.values()]
    axes[0].set_ylim(min(1, min(values)) - .12, max(1, max(values)) + .18)
    handles = []
    for ax, (metric, title) in zip(axes, (("batch", "End-to-end"), ("decode", "Decode only")), strict=True):
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10)
        ax.set_xscale("log", base=2)
        ax.set_xlim(batches[0] / 1.18, batches[-1] * 1.18)
        ax.set_xticks(batches, labels=[str(b) for b in batches])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("External requests per batch", labelpad=8)
        ax.grid(axis="y", color="#dce3ea", linewidth=.75)
        ax.axhline(1, color="#687784", linestyle="--", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#adb9c6")
        ax.tick_params(colors="#34495c")
        if len(groups) > 1:
            for group in groups[1:]:
                boundary = group[0]["batch"] / 2**.5
                ax.axvline(boundary, color="#adb9c6", linewidth=.9)
        for method, (label, color, marker, style) in METHODS.items():
            for i, group in enumerate(groups):
                line, = ax.plot([r["batch"] for r in group], [r["values"][method][metric] for r in group],
                                label=label, color=color, marker=marker, linestyle=style, markersize=5.2,
                                linewidth=1.8, markerfacecolor=color if i == 0 else "white")
                if ax is axes[0] and not i:
                    handles.append(line)
    axes[0].set_ylabel("Speedup vs. shared AR")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    fig.legend(handles=handles, ncols=5, loc="lower center", bbox_to_anchor=(.52, .097),
               frameon=False, fontsize=9)
    fig.text(.08, .045, "Lines connect only the same execution fingerprint. Open markers use a different fingerprint.",
             color="#425469", fontsize=10)
    fig.savefig(output.with_suffix(".png"), dpi=180)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORTS / "native_ouro14_d1_batch_speedup")
    args = parser.parse_args()
    config = read_json(CONFIG)
    data = [load_batch(batch, config) for batch in config["batch_sizes"]]
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("batch", "method", "end_to_end_speedup", "decode_speedup", "execution_source", "summary_sha256"))
        for row in data:
            for method, value in row["values"].items():
                writer.writerow((row["batch"], method, f'{value["batch"]:.8f}', f'{value["decode"]:.8f}',
                                 row["execution_source"], row["summary_sha256"]))
    render(data, args.output)


if __name__ == "__main__":
    main()
