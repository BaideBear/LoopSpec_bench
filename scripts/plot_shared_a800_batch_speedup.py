"""Plot pooled speedups for verified Ouro-1.4B batches."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
from math import isclose, isfinite
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import ROOT, decode_json_bytes, digest, read_json
from bench.recurrent.paired64 import MAX_CASES, batch_budget
from bench.recurrent.matrix import CONFIG, matrix_sha_matches, sha256_file
from scripts.audit_shared_a800 import A800, _execution_source, _kv_regime, _model_environment, _profile
from scripts.audit_single_pass_a800 import REPORT_KIND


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
ENGINE_FIELDS = ("cuda", "attention_backend", "backend_sha256", "native_packloop_sha256")
RUNTIME_PACKAGES = {"torch", "transformers", "triton", "sglang"}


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


def execution_environment(setup):
    runtime = setup.get("runtime")
    packloop = setup.get("packloop_adaptive")
    engine = packloop.get("calibration_identity") if isinstance(packloop, dict) else None
    if (not isinstance(runtime, dict) or not RUNTIME_PACKAGES <= runtime.keys()
            or any(not isinstance(v, str) or not v for v in runtime.values())
            or not isinstance(engine, dict)
            or any(not isinstance(engine.get(k), str) or not engine[k] for k in ENGINE_FIELDS)):
        raise ValueError("Missing runtime or attention engine provenance")
    return digest(dict(model=_model_environment(setup), attention={k: engine[k] for k in ENGINE_FIELDS}))


def load_batch(batch, config, directory=REPORTS, *, draft=1, summary=None):
    suffix = "" if draft == 1 else f"_d{draft}"
    path = summary or directory / f"native_ouro14{suffix}_historical_b{batch}_summary.json"
    raw = path.read_bytes()
    report = decode_json_bytes(path, raw)
    s = report["setup"]
    if ((report["kind"], report["status"], s["model"], s["draft"], s["batch"], s["workload"],
         s["gpu"], s["dtype"], _profile(s), _kv_regime(s)) !=
            ("shared_a800_cell_summary", "ok", "ouro-1.4b", draft, batch, "historical",
             A800, "float16", "native-packloop", dict(layout="rectangular", shared_prompt_kv=False))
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
    return dict(batch=batch, execution_source=_execution_source(s), execution_environment=execution_environment(s),
                summary_sha256=sha256(raw).hexdigest(), timing_sha256=report.get("timing_sha256"),
                gpu_uuid=s.get("gpu_uuid"), commit=s.get("git_commit"), pairs=expected, values=result)


def load_rerun(config, batches, coverage, expected_sha, *, draft=1, summaries=None, directory=REPORTS):
    raw = coverage.read_bytes()
    seal = decode_json_bytes(coverage, raw)
    if (sha256(raw).hexdigest() != expected_sha
            or (seal["kind"], seal["schema_version"], seal["matrix_sha256"], seal["attention_profile"])
            != ("shared_a800_matrix_coverage", 3, sha256_file(CONFIG), "native-packloop")):
        raise ValueError("Expected a pinned native-PackLoop coverage seal for the current matrix")
    export = seal["overall_export"]
    overall = coverage.with_name("overall.csv").read_bytes()
    rows = list(csv.DictReader(StringIO(overall.decode("utf-8"), newline="")))
    if sha256(overall).hexdigest() != export["sha256"] or len(rows) != export["rows"]:
        raise ValueError("Pooled performance export differs from the coverage seal")
    model, workload = "ouro-1.4b", "historical"
    cells = [c for c in seal["cells"] if (c["model"], c["workload"], c["draft"]) == (model, workload, draft)]
    if sorted(c["batch"] for c in cells) != config["batch_sizes"]:
        raise ValueError("Coverage seal is missing or repeats chart tiers")
    accepted = {c["batch"]: c for c in cells if c["status"] == "ok" and c["batch"] in batches}
    summaries = summaries or {}
    if summaries.keys() - accepted.keys():
        raise ValueError("Summary overrides require strictly accepted chart tiers")
    performance = {}
    for row in rows:
        if (row["model"], row["workload"], int(row["draft"]), row["acceptance_tier"]) != (
                model, workload, draft, "strict"):
            continue
        key = int(row["batch"]), row["method"]
        if key in performance:
            raise ValueError("Pooled performance export repeats a chart method")
        performance[key] = row
    if {key for key in performance if key[0] in batches} != set(product(accepted, METHODS)):
        raise ValueError("Pooled performance export does not match the strictly accepted chart tiers")

    data = []
    for batch in batches:
        item = load_batch(batch, config, directory, draft=draft, summary=summaries.get(batch))
        cell = accepted.get(batch)
        item["series"] = "current" if cell else "archived"
        if cell:
            timing = cell["timing"]["sha256"]
            expected_source = seal["execution_source_by_model"][model]
            pipeline = cell.get("pipeline")
            if ((item["timing_sha256"], item["gpu_uuid"], item["commit"], item["execution_source"])
                    != (timing, cell["gpu_uuid"], cell["commit"], expected_source)
                    or (cell["expected_pairs"], cell["observed_pairs"], cell["strict_pairs"]) != (item["pairs"],) * 3
                    or cell["baseline"] != "shared_ar"
                    or pipeline is not None and item["summary_sha256"] != pipeline["summary_sha256"]):
                raise ValueError(f"Batch {batch} summary does not match its accepted timing")
            for method, metrics in item["values"].items():
                row = performance[batch, method]
                if ((row["timing_sha256"], row["gpu_uuid"], row["commit"], row["execution_source_sha256"],
                     row["baseline"]) != (timing, item["gpu_uuid"], item["commit"], expected_source, "shared_ar")
                        or not all(isclose(metrics[name], float(row[f"{name}_speedup"]), rel_tol=1e-12)
                                   for name, _ in METRICS)):
                    raise ValueError(f"Batch {batch} {method} differs from pooled paired timing")
        data.append(item)
    return data


def curve_key(row):
    return row.get("series"), row["execution_source"], row["execution_environment"]


def load_single_pass(config, batches, coverage, expected_sha, *, draft=1, workload="historical"):
    if workload not in ("historical", "independent"):
        raise ValueError("Unknown single-pass workload")
    raw = coverage.read_bytes()
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Single-pass coverage digest differs")
    report = decode_json_bytes(coverage, raw)
    if (report["kind"], report["schema_version"], report["matrix_sha256"], report["profile"]) != (
            REPORT_KIND, 2, sha256_file(CONFIG), "native-packloop"):
        raise ValueError("Expected native-PackLoop single-pass coverage")
    target = [cell for cell in report["cells"] if
              (cell["model"], cell["draft"], cell["workload"]) == ("ouro-1.4b", draft, workload)]
    if sorted(cell["batch"] for cell in target) != config["batch_sizes"]:
        raise ValueError("Single-pass coverage has a missing or duplicate batch tier")
    datasets = len(config["datasets"])
    if workload == "historical":
        capacity = dict.fromkeys(config["batch_sizes"], HISTORICAL_CASES_PER_DATASET * datasets)
    else:
        samples = config["independent_samples_per_dataset"]
        capacity = {batch: samples // batch * datasets for batch in config["batch_sizes"]}
    plan_sha = report.get("mixed64_plan_sha256")
    if plan_sha is not None and (len(plan_sha) != 64 or any(c not in "0123456789abcdef" for c in plan_sha)):
        raise ValueError("Invalid mixed-batch plan fingerprint")
    quota = (batch_budget(config["batch_sizes"], capacity) if plan_sha is not None
             else {batch: min(size, MAX_CASES) for batch, size in capacity.items()})
    output = []
    for cell in sorted(target, key=lambda row: row["batch"]):
        if cell["batch"] not in batches or cell["status"] not in ("accepted", "mismatch"):
            continue
        summary = cell["summary"]
        cases = quota[cell["batch"]]
        if (summary["timed_cases"] != cases or summary["ar_executions"] != cases
                or set(summary["methods"]) != set(METHODS)):
            raise ValueError("Incomplete single-pass timing summary")
        values = {}
        for name, row in summary["methods"].items():
            matched = row["matched_cases"]
            ratios = row["speedup"]
            if type(matched) is not int or not 0 <= matched <= cases or (ratios is not None) != (matched == cases):
                raise ValueError("Single-pass method coverage and speedup disagree")
            if ratios is None:
                continue
            for _, metric in METRICS:
                ar, method = summary["shared_ar"][metric], row["timing"][metric]
                if (not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (ar, method, ratios[metric]))
                        or not isclose(ratios[metric], method / ar, rel_tol=1e-12)):
                    raise ValueError("Single-pass speedup differs from reported throughput")
            values[name] = {key: ratios[metric] for key, metric in METRICS}
        if (cell["accepted_methods"] != len(values)
                or cell["status"] != ("accepted" if len(values) == len(METHODS) else "mismatch")):
            raise ValueError("Single-pass acceptance count differs from the chart points")
        if values:
            output.append(dict(batch=cell["batch"], values=values, timed_cases=cases, gpu_uuid=cell["gpu_uuid"],
                               timing_sha256=cell["timing_sha256"], receipt_sha256=cell["receipt_sha256"],
                               execution_source=cell["execution_source"],
                               execution_environment=cell["execution_environment"], mixed64_plan_sha256=plan_sha))
    if not output:
        raise ValueError("No accepted single-pass chart points")
    return output


def series_segments(data, batches, *, method=None):
    """Do not connect measurements across an unmeasured tier or an execution change."""
    groups = []
    index = {b: i for i, b in enumerate(batches)}
    for row in data:
        if method is not None and method not in row["values"]:
            continue
        previous = groups[-1][-1] if groups else None
        if (previous is None or index[row["batch"]] != index[previous["batch"]] + 1
                or curve_key(row) != curve_key(previous)):
            groups.append([])
        groups[-1].append(row)
    return groups


def render(data, output, *, draft=1, batches=None, single_pass=False, workload="historical"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.8, 6.2))
    fig.subplots_adjust(left=.08, right=.96, top=.77, bottom=.25, wspace=.15)
    fig.text(.08, .949, "Ouro-1.4B  |  Batch speedup", fontsize=24, weight="bold", color="#152332")
    fig.text(.08, .896, f"NVIDIA A800  ·  FP16  ·  Draft depth {draft}  ·  {workload.title()} panel",
             fontsize=12, color="#425469")
    subtitle = "Pooled GSM8K, MATH-500 and HumanEval  |  Paired against shared full-depth SGLang AR"
    if single_pass:
        if data[0].get("mixed64_plan_sha256"):
            allocation = "64 executions across batch tiers"
        else:
            allocation = "15 cases per batch" if workload == "historical" else "Up to 64 executions per tier"
        subtitle = f"Single pass · {allocation} · Shared full-depth SGLang AR"
    fig.text(.08, .85, subtitle,
             fontsize=10, color="#425469")
    batches = [item["batch"] for item in data] if batches is None else batches
    groups = series_segments(data, batches)
    first_key = curve_key(data[0])
    labeled = "series" in data[0]
    missing = len(data) < len(batches)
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
            for prior, group in zip(groups, groups[1:]):
                if curve_key(prior[-1]) != curve_key(group[0]):
                    boundary = (prior[-1]["batch"] * group[0]["batch"])**.5
                    ax.axvline(boundary, color="#adb9c6", linewidth=.9)
        for method, (label, color, marker, style) in METHODS.items():
            eligible = series_segments(data, batches, method=method) if single_pass else groups
            for i, group in enumerate(eligible):
                filled = group[0]["series"] == "current" if labeled else curve_key(group[0]) == first_key
                line, = ax.plot([r["batch"] for r in group], [r["values"][method][metric] for r in group],
                                label=label, color=color, marker=marker, linestyle=style, markersize=5.2,
                                linewidth=1.8,
                                markerfacecolor=color if filled else "white")
                if ax is axes[0] and not i:
                    handles.append(line)
    axes[0].set_ylabel("Speedup vs. shared AR")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    fig.legend(handles=handles, ncols=5, loc="lower center", bbox_to_anchor=(.52, .097),
               frameon=False, fontsize=9)
    if single_pass:
        note = "Only verified points are shown. Gaps indicate missing or mismatched data; lines require the same runtime and GPU."
    elif labeled:
        note = "Filled: current audited run. Open: archived reference. Lines stay within the same run tier and fingerprint."
    elif missing:
        note = "Only selected verified tiers are shown. Lines connect adjacent tiers with the same fingerprint."
    else:
        note = "Lines connect only the same execution fingerprint. Open markers use a different fingerprint."
    fig.text(.08, .045, note, color="#425469", fontsize=10)
    fig.savefig(output.with_suffix(".png"), dpi=180)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=int, choices=(1, 2), default=1)
    parser.add_argument("--workload", choices=("historical", "independent"), default="historical",
                        help="Input panel to select from single-pass coverage")
    parser.add_argument("--batches", type=int, nargs="+", help="Explicitly choose verified tiers (default: full sweep)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rerun-coverage", type=Path, help="Pinned coverage.json next to its exported overall.csv")
    parser.add_argument("--rerun-coverage-sha256")
    parser.add_argument("--rerun-summary", action="append", nargs=2, default=[], metavar=("BATCH", "SUMMARY"),
                        help="Summary for a strictly accepted tier that uses a noncanonical filename")
    parser.add_argument("--single-pass-coverage", type=Path, help="Coverage exported by the single-pass auditor")
    parser.add_argument("--single-pass-coverage-sha256")
    args = parser.parse_args()
    config = read_json(CONFIG)
    tiers = config["batch_sizes"]
    selected = tiers if args.batches is None else sorted(args.batches)
    if len(selected) != len(set(selected)) or not set(selected) <= set(tiers):
        parser.error("Choose unique batch sizes from the frozen matrix")
    if selected != tiers and args.output is None:
        parser.error("Use an explicit output path for a partial sweep")
    if bool(args.rerun_coverage) != bool(args.rerun_coverage_sha256) or args.rerun_summary and not args.rerun_coverage:
        parser.error("Use --rerun-coverage and --rerun-coverage-sha256 together")
    if args.rerun_coverage and args.output is None:
        parser.error("Use an explicit output path for a coverage-bound rerun chart")
    if (bool(args.single_pass_coverage) != bool(args.single_pass_coverage_sha256)
            or args.single_pass_coverage and (args.rerun_coverage or args.output is None)):
        parser.error("Single-pass charts need a coverage path, its digest, and a separate output")
    if args.workload == "independent" and not args.single_pass_coverage:
        parser.error("Independent charts require single-pass coverage")
    output = args.output or REPORTS / f"native_ouro14_d{args.draft}_batch_speedup"
    if args.single_pass_coverage:
        if any(output.with_suffix(ext).exists() for ext in (".csv", ".pdf", ".png")):
            parser.error("Choose a new output path for the single-pass chart")
        data = load_single_pass(config, selected, args.single_pass_coverage, args.single_pass_coverage_sha256,
                                draft=args.draft, workload=args.workload)
        with output.with_suffix(".csv").open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            fields = ("timed_cases", "gpu_uuid", "timing_sha256", "receipt_sha256",
                      "execution_source", "execution_environment")
            writer.writerow(("batch", "method", "end_to_end_speedup", "decode_speedup", *fields))
            for row in data:
                for method, values in row["values"].items():
                    writer.writerow((row["batch"], method, values["batch"], values["decode"], *(row[k] for k in fields)))
        render(data, output, draft=args.draft, batches=tiers, single_pass=True, workload=args.workload)
        return
    if args.rerun_coverage:
        summaries = {int(batch): Path(path) for batch, path in args.rerun_summary}
        if len(summaries) != len(args.rerun_summary):
            parser.error("Use at most one summary override per batch")
        data = load_rerun(config, selected, args.rerun_coverage, args.rerun_coverage_sha256,
                          draft=args.draft, summaries=summaries)
    else:
        data = [load_batch(batch, config, draft=args.draft) for batch in selected]
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        base = ("batch", "method", "end_to_end_speedup", "decode_speedup")
        writer.writerow(base + (("series", "execution_source_sha256", "execution_environment_sha256", "summary_sha256")
                                if args.rerun_coverage else ("execution_source", "summary_sha256", "execution_environment")))
        for row in data:
            for method, value in row["values"].items():
                if args.rerun_coverage:
                    tail = (row["series"], row["execution_source"], row["execution_environment"], row["summary_sha256"])
                    ratios = (value["batch"], value["decode"])
                else:
                    tail = (row["execution_source"], row["summary_sha256"], row["execution_environment"])
                    ratios = (f'{value["batch"]:.8f}', f'{value["decode"]:.8f}')
                writer.writerow((row["batch"], method, *ratios, *tail))
    render(data, output, draft=args.draft, batches=tiers)


if __name__ == "__main__":
    main()
