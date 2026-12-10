"""Audit a finished matrix and export statistics and standalone comparison plots."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from .common import ROOT, MODELS, digest, read_json, write_json, unsupported_reason
from .report import reference_records

BASE = ROOT / "results/a800_20261125"
OUTPUT = BASE / "comparison_8192"
NATIVE_WFD = False


def checksum(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def audit_assets():
    import pyarrow.parquet as parquet
    fixed = read_json(ROOT / "data/loopspec_bench/fixed_samples.json")
    pins = read_json(ROOT / "configs/assets.json")
    manifests = {}
    # Audit only the models belonging to this historical matrix. Registering
    # another checkpoint for a future experiment must not change its assets.
    for model in read_json(ROOT / "configs/native_matrix.json")["models"]:
        directory = MODELS[model]
        path = ROOT / "models" / directory
        manifest = read_json(path / "benchmark_manifest.json")
        assert manifest["weights_verified"] and manifest["revision"] == pins["models"][manifest["repo"]]
        assert digest(manifest["files"]) == manifest["manifest_sha256"]
        for entry in manifest["files"]:
            assert (path / entry["path"]).stat().st_size == entry["bytes"]
            assert checksum(path / entry["path"]) == entry["sha256"]
        manifests[model] = manifest["manifest_sha256"]
    sources = {"gsm8k": (ROOT / "data/gsm8k/main/test-00000-of-00001.parquet", "openai/gsm8k"),
               "math500": (ROOT / "data/math500/test.jsonl", "HuggingFaceH4/MATH-500")}
    for dataset, (path, repo) in sources.items():
        assert checksum(path) == fixed["sources"][dataset]["file_sha256"]
        assert fixed["sources"][dataset]["revision"] == pins["datasets"][repo]
        original = (parquet.read_table(path).slice(0, 5).to_pylist() if path.suffix == ".parquet"
                    else [json.loads(line) for line in path.read_text().splitlines() if line.strip()][:5])
        selected = [sample for sample in fixed["records"] if sample["dataset"] == dataset]
        assert len(selected) == len(original) == 5
        for index, (sample, row) in enumerate(zip(selected, original)):
            assert sample["id"] == f"{dataset}:{index}" and sample["index"] == index
            assert sample["question"] == row["question" if dataset == "gsm8k" else "problem"]
            assert sample["answer"] == row["answer"]
            assert hashlib.sha256(sample["question"].encode()).hexdigest() == sample["question_sha256"]
    return fixed, manifests


def audit_records(fixed, manifests):
    reference = reference_records(BASE / "full/reference")
    assert len(reference) == 20
    jobs, records = {}, {}
    groups = (("full", {"loopcache"}), ("full_wfd_torch", {"wfd"}),
              ("full_servers_8192", {"loopspec", "copyloop"})) if NATIVE_WFD else (("full", None), ("full_servers_8192", None))
    for phase, methods in groups:
        for path in (BASE / phase / "main").glob("*.status.json"):
            status = read_json(path)
            job = status["job"]
            if methods is not None and job["method"] not in methods:
                continue
            assert job["id"] not in jobs
            jobs[job["id"]] = status
            reason = unsupported_reason(job["method"], job["batch_size"], job["mode"], job["draft_depth"])
            if reason:
                assert status["status"] == "unsupported"
                continue
            assert status["status"] == "ok", (job["id"], status["status"], status.get("reason"))
            assert job["max_new_tokens"] == 128 and job["repeats"] == 5 and job["dtype"] == "float16"
            assert job["mode"] == "greedy" and job["batch_policy"] == "replicate_each_fixed_prompt"
            if NATIVE_WFD and job["method"] == "wfd":
                assert job["wfd_attention"] == "torch"
            assert status["model_identity"]["manifest_sha256"] == manifests[job["model"]]
            baseline_modes = (False,) if job["method"] == "loopcache" else (False, True)
            expected = {(sample["id"], repeat, baseline) for sample in fixed["records"]
                        for repeat in range(5) for baseline in baseline_modes}
            rows = [json.loads(line) for line in Path(job["output"]).read_text().splitlines()]
            assert len(rows) == len(expected)
            assert {(r["sample_id"], r["repeat"], r["baseline"]) for r in rows} == expected
            for row in rows:
                assert row["method"] == job["method"] and row["model"] == job["model"]
                assert digest(row["input_ids"]) == row["input_sha256"]
                assert row["model_manifest_sha256"] == manifests[job["model"]]
                key = row["model"], row["sample_id"], row["input_sha256"], row["model_manifest_sha256"]
                assert key in reference and len(reference[key]) == 128
                assert len(row["token_ids"]) == job["batch_size"]
                assert all(len(tokens) == 128 for tokens in row["token_ids"])
                assert row["output_tokens"] == job["batch_size"] * 128
                assert np.isfinite(row["request_seconds"]) and row["request_seconds"] > 0
                expected_scope = "client_request" if job["method"] in ("loopspec", "copyloop") else "engine_request"
                assert row["timing_scope"] == expected_scope
            records[job["id"]] = rows
    config = read_json(ROOT / "configs/matrix.json")
    expected_ids = {f"{method}_{model}_d{depth}_b{batch}_{mode}"
                    for method, model, depth, batch, mode in itertools.product(
                        config["methods"], config["models"], config["draft_depths"], config["batch_sizes"], config["modes"])}
    assert set(jobs) == expected_ids and len(records) == 32
    assert sum(len(rows) for rows in records.values()) == 2600
    return jobs, records


def statistics_rows(summary, records):
    result = []
    for item in summary["results"]:
        row = {key: item.get(key) for key in ("job_id", "method", "model", "dataset", "draft_depth", "batch_size", "status", "eligible_for_ranking")}
        if item["status"] == "unsupported":
            result.append(row)
            continue
        assert item["status"] in ("ok", "correctness_failed") and item["complete"]
        rows = [r for r in records[item["job_id"]] if r["dataset"] == item["dataset"]]
        samples = sorted({r["sample_id"] for r in rows})
        spec = np.array([statistics.median(r["request_seconds"] for r in rows
                            if r["sample_id"] == sample and not r["baseline"]) for sample in samples])
        own = [r for r in rows if r["baseline"]]
        ar = (np.array([statistics.median(r["request_seconds"] for r in own if r["sample_id"] == sample)
                        for sample in samples]) if own else None)
        token_counts = {r["output_tokens"] for r in rows if not r["baseline"]}
        assert len(token_counts) == 1
        tokens = token_counts.pop()
        tps = tokens * len(samples) / spec.sum()
        assert np.isclose(tps, item["request_tokens_per_second"], rtol=1e-12)
        draws = np.random.default_rng(20261125 + (item["dataset"] == "math500")).integers(0, len(samples), size=(1000, len(samples)))
        throughput_ci = np.quantile(tokens * len(samples) / spec[draws].sum(axis=1), [.025, .975])
        row.update(timing_scope=rows[0]["timing_scope"], request_tokens_per_second=float(tps),
                   request_tps_ci95_low=float(throughput_ci[0]), request_tps_ci95_high=float(throughput_ci[1]),
                   mean_sample_median_request_seconds=float(spec.mean()),
                   decode_tokens_per_second=item.get("decode_tokens_per_second"),
                   peak_allocated_bytes=item.get("peak_allocated_bytes"), unique_samples=len(samples),
                   repeats=len({r["repeat"] for r in rows}))
        if ar is not None:
            speedup = ar.sum() / spec.sum()
            assert np.isclose(speedup, item["paired_request_speedup"], rtol=1e-12)
            speedup_ci = np.quantile(ar[draws].sum(axis=1) / spec[draws].sum(axis=1), [.025, .975])
            row.update(own_ar_speedup=float(speedup), own_ar_speedup_ci95_low=float(speedup_ci[0]),
                       own_ar_speedup_ci95_high=float(speedup_ci[1]), paired_speedup_geomean=float(np.exp(np.log(ar / spec).mean())),
                       own_ar_mean_sample_median_seconds=float(ar.mean()))
        result.append(row)
    return result


def plots(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {"wfd": "#0072B2", "loopspec": "#D55E00", "copyloop": "#009E73", "loopcache": "#CC79A7"}
    for field, ylabel, name in (("request_tokens_per_second", "Request tokens/s (log scale)", "throughput"),
                                ("own_ar_speedup", "Speedup over own native AR", "own_ar_speedup")):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for i, model in enumerate(("ouro-1.4b", "ouro-2.6b")):
            for j, dataset in enumerate(("gsm8k", "math500")):
                ax = axes[i, j]
                for method, color in colors.items():
                    for depth in (1, 2):
                        selected = sorted((r for r in rows if r["model"] == model and r["dataset"] == dataset
                            and r["method"] == method and r["draft_depth"] == depth and r.get(field) is not None), key=lambda r:r["batch_size"])
                        if not selected:
                            continue
                        x, y = [r["batch_size"] for r in selected], [r[field] for r in selected]
                        ax.plot(x, y, color=color, linestyle="-" if depth == 1 else "--", linewidth=1.4)
                        for r in selected:
                            ax.scatter(r["batch_size"], r[field], color=color,
                                       marker="o" if depth == 1 else "s", s=40, zorder=3)
                            if not r["eligible_for_ranking"]:
                                ax.scatter(r["batch_size"], r[field], color="#b2182b", marker="x", s=65, zorder=4)
                ax.set(title=f"{model} / {dataset}", xlabel="Replicated-prompt batch size", ylabel=ylabel, xticks=[1, 2, 4], xlim=(.8, 4.2))
                if name == "throughput": ax.set_yscale("log")
                else: ax.axhline(1, color="grey", linewidth=.7, linestyle=":")
                ax.grid(True, alpha=.25)
        handles = [Line2D([], [], color=color, label=method + (" (client)" if method in ("loopspec", "copyloop") else " (engine)"))
                   for method,color in colors.items() if any(r["method"] == method and r.get(field) is not None for r in rows)]
        handles += [Line2D([], [], color="black", marker="o", label="depth 1"), Line2D([], [], color="black", marker="s", linestyle="--", label="depth 2"),
                    Line2D([], [], color="#b2182b", marker="x", linestyle="none", label="sequence mismatch")]
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8)
        fig.suptitle("Native runtime comparison: 128 output tokens, 5 prompts/dataset, 5 repeats")
        fig.tight_layout(rect=(0, .09, 1, .95))
        fig.savefig(OUTPUT / f"{name}.png", dpi=180)
        fig.savefig(OUTPUT / f"{name}.pdf")
        plt.close(fig)


def write_report(rows, audit):
    """Explain the completed measurements without ranking incompatible scopes."""
    counts = audit["correctness_counts"]
    lines = ["# 四种原生方法比较（A800，2026-11-25）", "",
        f"32 个支持配置均已执行完成，16 个配置由原生实现明确判定不支持。共审计 {audit['measured_request_records']} 条测量记录、"
        f"{audit['output_tokens']} 个输出 token。模型、数据文件哈希和四套环境依赖检查通过。", "",
        f"按配置与数据集拆分，64 个已测结果中 {counts.get('ok', 0)} 个通过严格序列检查，"
        f"{counts.get('correctness_failed', 0)} 个存在逐 token 差异。执行成功与序列一致性分别记录；差异结果保留性能数据，但不参与有效排名。", "",
        "## 测量口径", "",
        "Ouro-1.4B/2.6B；GSM8K 与 MATH-500 各取原始 test 顺序前 5 题；分别在第1次或第2次循环后采样草稿；batch 1/2/4；"
        "FP16、greedy、目标 4 次循环、固定生成 128 token（忽略 EOS）、预热 1 次、测量 5 次。batch 内是同一道题的独立副本。"
        "每项任务独占一张 A800-SXM4-80GB；不同配置可在不同 GPU 上同时运行。", "",
        "WFD 使用作者默认 torch 后端，LoopCache 使用 flash/method 1，LoopSpec 与 CopyLoop 使用 triton，服务端物理 KV 容量均为 8192。"
        "本报告比较固定版本原生系统，包含其 kernel 与调度差异，不能解释为算法本身的纯收益。", "",
        "吞吐 = 每题一次请求的输出 token 数之和 / 每题 5 次请求耗时中位数之和。加速比 = 同框架原生 AR 请求耗时中位数总和 / 投机耗时中位数总和。"
        "服务端测客户端完整请求时间，进程内方法测 engine 请求时间；两个层级分开解释。LoopCache 缺少合格同路径 AR，相关值留空。", "",
        "独立 HF 四循环 AR 仅用于完整 token 序列核验，不作为性能分母。合格要求全部题目、全部重复和 batch 内全部副本均通过。"
        "序列差异不等于数学答案错误；本实验未测完整数据集准确率。", "",
        "## 在相同模型、数据集、batch 和计时层级内的观察", "",
        "以下仅在通过校验的已测的第1次或第2次循环后采样候选中选择最高吞吐；未通过项不参与选择。每数据集只有 5 题，不能据此建立一般性排名。", "",
        "| 模型 | 数据集 | batch | 计时层级 | 已测合格候选中的最高吞吐 | token/s |",
        "| --- | --- | ---: | --- | --- | ---: |"]
    for model, dataset, batch, scope in itertools.product(("ouro-1.4b", "ouro-2.6b"), ("gsm8k", "math500"), (1, 2, 4), ("engine_request", "client_request")):
        candidates = [r for r in rows if r["model"] == model and r["dataset"] == dataset and r["batch_size"] == batch
                      and r.get("timing_scope") == scope and r.get("eligible_for_ranking")]
        if not candidates:
            continue
        best = max(candidates, key=lambda r:r["request_tokens_per_second"])
        lines.append(f"| {model} | {dataset} | {batch} | {scope} | {best['method']} / depth {best['draft_depth']} | {best['request_tokens_per_second']:.2f} |")
    lines += ["", "### 相对各自原生 AR", "",
        "下列范围覆盖通过严格校验的已测模型、数据集、batch 与深度组合，各方法的 AR 分母不同。", "",
        "| 方法 | 合格结果数 | 同框架 AR 加速比范围 |",
        "| --- | ---: | ---: |"]
    for method in ("wfd", "loopspec", "copyloop", "loopcache"):
        good = [r for r in rows if r["method"] == method and r.get("eligible_for_ranking")]
        values = [r["own_ar_speedup"] for r in good if r.get("own_ar_speedup") is not None]
        extent = f"{min(values):.2f}–{max(values):.2f}×" if values else "无合格同路径 AR"
        lines.append(f"| {method} | {len(good)} | {extent} |")
    lines += ["", "## 完整比较", "",
              "单位为总输出 token/s，包含 batch 内全部副本。`不一致` 表示严格序列检查失败；`不支持` 是原生 batch 限制。"
              "吞吐和同框架 AR 加速比的 95% 区间见 comparison.csv / analysis.json，按原始题目 ID 做 1000 次 bootstrap。"]
    for model, dataset in itertools.product(("ouro-1.4b", "ouro-2.6b"), ("gsm8k", "math500")):
        lines += ["", f"### {model} / {dataset}", "",
            "| 方法 | depth | batch | 计时层级 | token/s | 同框架 AR 加速比 | 校验 |",
            "| --- | ---: | ---: | --- | ---: | ---: | --- |"]
        for row in sorted((r for r in rows if r["model"] == model and r["dataset"] == dataset), key=lambda r:(r["method"], r["draft_depth"], r["batch_size"])):
            value = lambda field: f"{row[field]:.2f}" if row.get(field) is not None else "—"
            label = {"ok":"通过", "correctness_failed":"不一致", "unsupported":"不支持"}[row["status"]]
            lines.append(f"| {row['method']} | {row['draft_depth']} | {row['batch_size']} | {row.get('timing_scope', '—')} | {value('request_tokens_per_second')} | {value('own_ar_speedup')} | {label} |")
    lines += ["", "## 复核入口", "",
        "[原始汇总](summary.json)、[序列差异](correctness_differences.json)、[审计](audit.json)、[统计表](comparison.csv)、"
        "[吞吐图](throughput.png)、[同框架 AR 加速比图](own_ar_speedup.png)。图表红叉保留方法颜色与深度标记，并指明序列差异。", "",
        "主结果只取 full_wfd_torch 的 WFD、full 的 LoopCache 和 full_servers_8192 的 LoopSpec/CopyLoop；独立参考来自 full/reference。"
        "comparison_8192 中的 WFD SDPA 对照与旧容量不足的服务失败记录均单独保留，不混入主比较。", ""]
    (OUTPUT / "report.md").write_text("\n".join(lines))


def finalize():
    summary = read_json(OUTPUT / "summary.json")
    if not summary["execution_finished"]:
        return False
    assert summary["job_status_counts"] == {"ok": 32, "unsupported": 16}, summary["job_status_counts"]
    fixed, manifests = audit_assets()
    jobs, records = audit_records(fixed, manifests)
    environments = {}
    for method in ("wfd", "loopcache", "loopspec", "copyloop"):
        python = ROOT / ".venvs" / method / "bin/python"
        result = subprocess.run([str(ROOT / ".local/bin/uv"), "pip", "check", "--python", str(python)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        environments[method] = {"python": subprocess.check_output([str(python), "--version"], text=True).strip(), "dependency_check": "passed"}
    rows = statistics_rows(summary, records)
    assert len(rows) == 96
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUTPUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUTPUT / "analysis.json", {"rows": rows, "bootstrap_resamples": 1000,
        "bootstrap_unit": "original sample ID, paired across own AR/speculation after within-sample repetition median",
        "note": "Five fixed prompts per dataset; intervals do not establish full-dataset accuracy or a general ranking. Timing scopes remain distinct."})
    plots(rows)
    audit = {"all_passed": True, "executed_jobs": len(records), "unsupported_jobs": 16,
             "measured_request_records": sum(map(len, records.values())),
             "output_tokens": sum(r["output_tokens"] for values in records.values() for r in values),
             "model_manifests": manifests, "datasets": fixed["sources"], "environments": environments,
             "correctness_counts": dict(Counter(r["status"] for r in rows)),
             "eligible_result_rows": sum(bool(r.get("eligible_for_ranking")) for r in rows)}
    write_json(OUTPUT / "audit.json", audit)
    if NATIVE_WFD:
        write_report(rows, audit)
    print(json.dumps(audit, indent=2), flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--native-wfd", action="store_true")
    args = parser.parse_args()
    NATIVE_WFD = args.native_wfd
    if NATIVE_WFD:
        OUTPUT = BASE / "comparison_native"
    while not finalize():
        if not args.watch:
            raise SystemExit("Formal matrix is still running; final artifacts were not generated")
        print("Waiting for the complete formal matrix before final audit and plotting", flush=True)
        time.sleep(30)
