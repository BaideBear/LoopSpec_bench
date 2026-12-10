"""Audit two sparse-chain development arms without rerunning a model."""
from datetime import datetime, timezone
from html import escape
import json

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent.forest_evaluation import validate_arm
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_huginn_sparse_chain import METHODS, reference
from scripts.report_h800_fixed_main import contents, sealed
from scripts.report_huginn_operator_modes import frozen_case

DIRECTORY = ROOT/"docs/research/global_speculation_forest/experiments/20261206-huginn-sparse-chain"


def audit():
    records, case = frozen_case(64)
    control = reference(records, case)
    controls = {name:dict(
        output_tokens=arm["timing"]["output_tokens"],
        seconds=arm["timing"]["batch_seconds"],
        tokens_per_second=arm["timing"]["output_tokens"]/arm["timing"]["batch_seconds"],
        loop_rows=arm["timing"]["loop_rows"], recurrent_forwards=arm["timing"]["recurrent_forwards"])
        for name, arm in control["arms"].items()}
    directory = DIRECTORY/"group-archives"
    arms, failures = [], []
    for method in METHODS:
        path = directory/f"{method}-slot-00.json"
        if not path.exists():
            continue
        receipt = read_json(path)
        if (receipt["identity"]["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or receipt["identity"]["batch"] != 64
                or receipt["identity"]["key"] != method or not receipt["readback_verified"]):
            raise ValueError("Sparse-chain receipt scope changed")
        files = contents(directory/receipt["archive"], receipt)
        inputs, setup = (json.loads(files[name]) for name in ("inputs.json", "setup.json"))
        if (inputs["source"] != receipt["identity"]["execution_source"]
                or setup["source"] != inputs["source"] or inputs["formal64"]
                or inputs["samples"] != list(case) or inputs["source_slot"] != 0
                or inputs["input_tokens"] != [list(records[k][0]) for k in case]
                or inputs["tokens"] != 128 or inputs["warmup"] != 4
                or inputs["methods"] != list(METHODS) or not inputs["no_new_ar"]
                or not inputs["no_new_calibration"] or inputs["timings_per_successful_arm"] != 1
                or any(inputs[k] for k in ("tree", "suffix", "shared_coda"))
                or inputs["candidate_readout_depths"] != [8, 16, 24, 32]
                or setup["options"]["coda_depths"] != [8, 16, 24, 32]
                or setup["gpu_uuid"] != control["setup"]["gpu_uuid"]
                or not setup["pinned_metadata"]
                or setup["control_archive_sha256"] != control["receipt"]["sha256"]):
            raise ValueError("Sparse-chain target, inputs, runtime or controls changed")
        arm = sealed("arm.json.gz", files[f"{method}/arm.json.gz"])
        validate_arm(arm, case, records, 128, 0, False)
        if arm["key"]["binding_sha256"] != digest(setup) or arm["key"]["arm"] != method:
            raise ValueError("Sparse-chain arm lost its setup binding")
        validation = json.loads(files[f"{method}/validation.json"])
        sequences, baseline = arm["sequences"], control["arms"]["ar"]["sequences"]
        differences = [next((dict(index=i, actual=a, ar=b) for i, (a, b) in
            enumerate(zip(seq, ref, strict=True)) if a != b), None)
            for seq, ref in zip(sequences, baseline, strict=True)]
        if (validation["first_differences"] != differences
                or validation["matched"] != (not any(differences))
                or validation["timed_executions"] != 1):
            raise ValueError("Sparse-chain output validation does not recompute")
        timing = arm["timing"]
        policy = timing["sparse_chain"]
        if (policy["target_depth"] != 32 or policy["draft_depths"] != [8, 16, 24]
                or policy["progress_guard"] != (method == "huginn_progress_chain")
                or any(policy[k] for k in ("tree", "suffix", "shared_coda"))
                or not policy["full_target_commit_required"]):
            raise ValueError("Sparse-chain policy differs from predeclaration")
        rate = timing["output_tokens"]/timing["batch_seconds"]
        if rate != validation["tokens_per_second"]:
            raise ValueError("Sparse-chain throughput does not recompute")
        arms.append(dict(method=method, matched=validation["matched"], timing=timing,
            validation=validation, archive_sha256=receipt["sha256"],
            tokens_per_second=rate,
            observed_ratio_to_pinned_wavefront=rate/controls["wavefront"]["tokens_per_second"],
            observed_ratio_to_pinned_forest_full=rate/controls["forest_full"]["tokens_per_second"]))
    for path in sorted(directory.glob("*-failed-slot-00.json")):
        receipt = read_json(path)
        files = contents(directory/receipt["archive"], receipt)
        failures.extend(json.loads(raw) for name, raw in files.items()
                        if name.endswith("/failure.json"))
    return dict(kind="huginn-sparse-chain-development-audit-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), formal64=False,
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, batch=64, slot=0,
        expected_new_timings=2, archived_new_timings=len(arms),
        all_arms_archived=len(arms) == 2, all_archived_outputs_match=all(a["matched"] for a in arms),
        references=controls, arms=arms, failures=failures,
        reference_archive_sha256=control["receipt"]["sha256"],
        complete=bool(len(arms) == 2 and not failures),
        caveats=["one development slot, not formal64 or SOTA",
                 "controls reused across process/time on same physical GPU",
                 "candidate separate coda banks use D24 instead of unused D4",
                 "suppressed decisions do not suppress mandatory coda KV or vocabulary rows"],
        goal_complete=False)


def main():
    report = audit()
    write_json(DIRECTORY/"audit.json", report)
    values = {name:r["tokens_per_second"] for name, r in report["references"].items()}
    values.update({arm["method"]:arm["tokens_per_second"] for arm in report["arms"]})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.barh(list(values), list(values.values()))
    for index, arm in enumerate(report["arms"], len(report["references"])):
        if not arm["matched"]:
            bars[index].set_hatch("//")
    ax.set_xlabel("Output tokens / second")
    ax.set_title("Huginn H800 B64, original slot-00 (one timed run per new arm)")
    fig.tight_layout()
    fig.savefig(DIRECTORY/"throughput.svg")
    plt.close(fig)
    rows = "".join(f"<tr><td>{escape(a['method'])}</td><td>{a['tokens_per_second']:.3f}</td>"
        f"<td>{a['matched']}</td><td>{a['timing']['sparse_chain']['suppressed_readouts']}</td></tr>"
        for a in report["arms"])
    (DIRECTORY/"report.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Huginn无树稀疏反馈链</title><style>body{{font:16px system-ui;max-width:1100px;margin:32px auto}}
td,th{{padding:8px;border:1px solid #ccd}}table{{border-collapse:collapse}}img{{max-width:100%}}</style>
<h1>B64原冻结slot00：归档新计时 {report['archived_new_timings']}/2</h1>
<p>每请求128输出，warmup4排除，每个新候选只计时一次，直接复用同卡pinned控制与SGLang AR。
只显示已归档的实测值，缺失值不补0×；未归档不意味着未运行。</p>
<img src="throughput.svg" alt="已归档的开发组吞吐">
<table><tr><th>候选</th><th>token/s</th><th>完整输出匹配</th><th>跳过浅层决策数</th></tr>{rows}</table>
<p>这不是正式64批或SOTA证据。候选无树、无suffix、无shared-coda；
D24替换未用D4，checkpoint改变的真实成本计入墙钟。
跳过浅层决策仍保留attention-bearing coda KV写入，本版未跳过词表投影。</p>
<p>归档失败数：{len(report['failures'])}。原始OOM/容量/其他失败及逐请求差异见
<a href="audit.json">审计</a>；协议见<a href="README.md">预声明</a>。</p></html>""")
    print(json.dumps(dict(archived=report["archived_new_timings"],
                         failures=len(report["failures"]), complete=report["complete"])))


if __name__ == "__main__":
    main()
