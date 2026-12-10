"""Independently replay diagnostic records, without inference or new timing."""
import base64
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import gzip

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import markdown

from bench.common import ROOT, digest, read_json
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.forest_opportunity import summarize
from bench.recurrent.matrix import sha256_file
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "20261205-huginn-attribution-controls"
SOURCE = "bc4e11556daaadf9d63288fdab43c83b2b2d6071"


def main():
    launch = read_json(HERE / "launch.json")
    status = read_json(HERE / "status.json")
    backup = read_json(HERE / "terminal-backup.json")
    assert launch["code_commit"] == SOURCE and launch["timed_arms"] == 0
    assert status["stage"] == "complete" and len(status["terminal"]) == 2
    assert all(x["accepted"] and x["returncode"] == 0 for x in status["terminal"])
    assert backup["readback_verified"] and backup["sha256"] == backup["readback_sha256"]
    metrics, stage_histograms = [], {}
    for batch in (64, 8):
        name = f"independent-b{batch}"
        packet, binding = unseal(HERE / (name + ".json.gz")), unseal(HERE / (name + "-binding.json"))
        original = unseal(REFERENCE / (name + ".json.gz"))
        terminal = read_json(HERE / (name + "-terminal.json"))
        assert terminal["result_sha256"] == sha256_file(HERE / (name + ".json.gz"))
        assert terminal["log_sha256"] == sha256_file(HERE / (name + ".log"))
        assert all(digest(packet[k]) == digest(v) for k, v in binding.items())
        assert packet["reference_sha256"] == sha256_file(REFERENCE / (name + ".json.gz"))
        assert packet["code_commit"] == SOURCE and packet["original_frozen_sha256"] == ORIGINAL_FROZEN_SHA
        assert packet["gpu_uuid"] == original["gpu_uuid"] == launch["gpu_uuid"]
        assert not packet["performance_measurement"] and not packet["causal_counterfactual"]
        assert packet["samples"] == original["samples"] and packet["input_sha256"] == original["input_sha256"]
        assert packet["arena"] == original["arena"]
        for source in ("bench/recurrent/forest.py", "bench/recurrent/runtime.py",
                       "bench/recurrent/sglang_huginn.py", "bench/recurrent/benchmark.py"):
            raw = subprocess.check_output(["git", "-C", str(ROOT), "show", SOURCE + ":" + source])
            assert sha256(raw).hexdigest() == original["sources"][source]
        for cache in packet["order"]:
            saved = packet["outputs"][cache]
            old = original["cases"][0]["arms"][f"{cache}_plain_independent"]
            ar = original["cases"][0]["arms"]["ar"]
            assert packet["configurations"][cache] == original["profiles"][f"{cache}_plain_independent"]
            for actual, previous, target in zip(saved["requests"], old["requests"], ar["requests"], strict=True):
                assert all(actual[k] == previous[k] for k in actual)
                assert actual["output_sha256"] == target["output_sha256"]
            assert saved["physical_readout"] == old["physical_readout"]
            assert saved["forest"]["work"] == old["forest"]["work"]
            trace = HERE / f"{name}-{cache}.jsonl.gz"
            assert sha256_file(trace) == saved["trace_sha256"]
            with gzip.open(trace, "rt") as f:
                analysis = summarize(json.loads(line) for line in f)
            assert digest(analysis) == digest(saved["analysis"])
            counts = analysis["counts"]
            assert counts["executed_rows"] == old["loop_rows"]
            assert counts["steps"] == old["recurrent_forwards"]
            assert counts["commit_events"] == 127 * batch
            row = dict(batch=batch, coda=cache, **counts)
            row["committed_compute_fraction"] = counts["commit_events"] * 32 / counts["executed_rows"]
            row["hindsight_remaining_vs_confidence"] = (
                counts["hindsight_remaining_committed_row_steps"] /
                counts["hindsight_confidence_committed_row_steps"] - 1)
            for output, numerator, denominator in (
                ("root_diverse_step_fraction", "root_progress_diverse_steps", "steps"),
                ("optional_diverse_step_fraction", "optional_progress_diverse_steps", "steps"),
                ("choice_disagreement_step_fraction", "choice_disagreement_steps", "steps"),
                ("multirow_bundle_fraction", "multirow_bundles", "executed_rows"),
            ):
                row[output] = counts[numerator] / counts[denominator]
            metrics.append(row)
            stage_histograms[(batch, cache)] = analysis["executed_stage_histogram"]
    fields = list(dict.fromkeys(k for r in metrics for k in r))
    with (HERE / "metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    audit = dict(source=SOURCE, diagnostic_groups=2, traces=4, timed_arms=0, formal_groups=0,
                 all_recorded_outputs_and_work_match=True, all_recorded_shared_ar_digests_match=True,
                 all_raw_traces_replayed=True, direct_persistent_backup_get_verified=True,
                 fixed_plan_sha256=ORIGINAL_FROZEN_SHA, goal_complete=False,
                 interpretation="Observed opportunity only; no causal counterfactual and no throughput claim")
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for r in metrics:
        name = f"B{r['batch']} / {r['coda']}"
        h = stage_histograms[r["batch"], r["coda"]]
        total = sum(h.values())
        axes[0].plot(range(32), [h.get(str(i), 0) / total for i in range(32)], label=name)
    axes[0].set(xlabel="Completed recurrent iterations before execution",
                ylabel="Fraction of executed rows", title="Actual partial-state distribution")
    axes[0].legend(fontsize=8)
    labels = [f"B{r['batch']}\n{r['coda']}" for r in metrics]
    x = list(range(len(metrics)))
    axes[1].bar([v-.18 for v in x], [r["root_diverse_step_fraction"] for r in metrics],
                width=.36, label="Different root stages")
    axes[1].bar([v+.18 for v in x], [r["choice_disagreement_step_fraction"] for r in metrics],
                width=.36, label="Hypothetical choices differ")
    axes[1].set(xticks=x, xticklabels=labels, ylim=(0, 1), ylabel="Fraction of steps",
                title="Opportunity indicators; not measured speedup")
    axes[1].legend(fontsize=8)
    fig.savefig(HERE / "opportunities.png", dpi=150)
    plt.close(fig)
    table = "| B | Coda | 实际步数 | root进度不同的步占比 | 一步选择不同的步占比 | 需多行依赖闭包的行占比 |\n"
    table += "| --- | --- | --- | --- | --- | --- |\n"
    for r in metrics:
        table += (f"| {r['batch']} | {r['coda']} | {r['steps']} | "
                  f"{r['root_diverse_step_fraction']:.2%} | {r['choice_disagreement_step_fraction']:.2%} | "
                  f"{r['multirow_bundle_fraction']:.2%} |\n")
    text = ("# Huginn部分循环状态机会诊断\n\n"
            "两组四条真实GPU轨迹已完成，全部输出、每请求工作、core次数和读出量匹配已保存的同语义控制，"
            "同时匹配已保存的共同SGLang AR输出digest。没有新增速度测量。\n\n" + table +
            "\n这些数值检验是否存在状态/依赖/分配差异，不能直接证明新调度器更快。"
            "假想选择在相同实际轨迹上施加root+每请求一行的上限；并未重放被改变选择之后的轨迹。"
            "hindsight列使用原策略最终提交节点标签，只用于诊断，未用于在线决策。\n\n"
            "B64中root进度不同约占95%的步，但需多行祖先闭包的动作只有约0.17%–0.26%；"
            "B8的多行闭包比例约42%。依赖闭包不能单独作为高batch收益的解释。"
            "四条轨迹的简单剩余工作加权均未改善事后提交行指标；这不是不同调度的因果比较。\n\n"
            "四条原始轨迹的unselected_partial_node_steps均为0：现有候选保留后全部推进。"
            "下一步可验证的是将驻留预算与执行预算分开，真实暂停、恢复候选，并保留metadata优化。"
            "这一步仍需实际计时与强逐请求对照，当前报告没有新增加速比。\n\n"
            "[原始指标](metrics.csv) · [审计](audit.json) · [预声明](README.md)\n")
    (HERE / "findings.md").write_text(text)
    image = base64.b64encode((HERE / "opportunities.png").read_bytes()).decode()
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Huginn状态机会诊断</title>'
            '<style>body{font:16px/1.8 system-ui;max-width:1100px;margin:40px auto;padding:0 20px}'
            'img{max-width:100%}table{border-collapse:collapse}th,td{border:1px solid #ccd;padding:8px}'
            '</style><h1>部分循环状态机会诊断</h1>'
            f'<img src="data:image/png;base64,{image}">'
            + markdown.markdown(text, extensions=["tables", "fenced_code"]) + '</html>')
    (HERE / "report.html").write_text(html)
    raw_files = []
    for trace in sorted(HERE.glob("independent-b*-*.jsonl.gz")):
        raw_files.append(dict(file=trace.name, bytes=trace.stat().st_size, sha256=sha256_file(trace)))
    (HERE / "raw-trace-manifest.json").write_text(json.dumps(
        dict(files=raw_files, archive=backup,
             policy="Raw traces stay outside Git; retained locally and in readback-verified archive"),
        indent=2) + "\n")
    print(json.dumps(dict(audit=audit, metrics=metrics)))


if __name__ == "__main__":
    main()
