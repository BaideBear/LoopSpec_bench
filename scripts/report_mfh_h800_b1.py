"""Rebuild the native B1 quota from immutable packets, including disclosed carry."""
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import tarfile
import tempfile

from bench.common import ROOT, decode_json_bytes, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import validate_arm
from bench.recurrent.matrix import CONFIG
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_mfh_h800_qualification import control
from scripts.report_h800_fixed_main import contents, sealed
from scripts.report_huginn_h800_fixed64 import FROZEN, INPUT_ARCHIVE
from scripts.report_mfh_h800_qualification import DIRECTORY, audit as qualification

BASE = ROOT/"docs/research/global_speculation_forest/experiments/20261205-huginn-h800-fixed64/group-archives"
METHODS = ("ar", "wavefront", "loopspec", "copyloop", "loopfill", "forest_full")


def frozen_slots():
    config = read_json(CONFIG)
    with tempfile.TemporaryDirectory() as temporary:
        assets = Path(temporary)
        with tarfile.open(INPUT_ARCHIVE) as archive:
            manifest = json.load(archive.extractfile("manifest.json"))
            for checksum, path in (
                    (config["canonical"]["sha256"], assets/config["canonical"]["path"]),
                    (config["independent_cohort_sha256"], assets/"cohort.json")):
                item, = [f for f in manifest["files"] if f["sha256"] == checksum]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(item["path"]).read())
        records, cases = paired64.load_cases(config, assets, assets/"cohort.json",
                                             "huginn-3.5b", "independent", 1)
        slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), config,
                                      "huginn-3.5b", "independent", 1, records, cases)
    if len(slots) != 10:
        raise ValueError("Original B1 quota changed")
    return records, slots


def audit():
    records, slots = frozen_slots()
    first = qualification()["attempts"][-1]
    if first["version"] != "v3" or first["status"] != "matched":
        raise ValueError("Carry requires a completed audited qualification")
    carry_dir = DIRECTORY/"continuation-v3/group-archives"
    carry_receipt = read_json(carry_dir/"b1-native-slot-00.json")
    carry_files = contents(carry_dir/carry_receipt["archive"], carry_receipt)
    carry_setup = json.loads(carry_files["native/setup.json"])
    carry_options = json.loads(carry_files["native/generation-options.json"])
    rows = [dict(slot=0, carried=True, status=first["status"],
                 seconds=first["batch_seconds"], tokens_per_second=first["tokens_per_second"],
                 archive_sha256=first["archive_sha256"],
                 external_gpu_pids_before=first["external_gpu_pids_before"],
                 external_gpu_pids_after=first["external_gpu_pids_after"])]
    directory = DIRECTORY/"b1-completion/group-archives"
    failures = []
    for slot, case in enumerate(slots[1:], 1):
        path = directory/f"native-b1-slot-{slot:02d}.json"
        if not path.exists():
            continue
        receipt = read_json(path)
        if (not receipt["readback_verified"] or receipt["identity"]["batch"] != 1
                or receipt["identity"]["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or receipt["identity"]["slot"] != f"slot-{slot:02d}"):
            raise ValueError("Continuation receipt differs from frozen scope")
        files = contents(directory/receipt["archive"], receipt)
        inputs, setup = (json.loads(files[name]) for name in ("inputs.json", "setup.json"))
        if (inputs["formal64"] or not inputs["external_native_b1_quota_only"]
                or inputs["original_frozen_sha256"] != ORIGINAL_FROZEN_SHA
                or inputs["samples"] != [list(s) for s in slots] or inputs["carried_slots"] != [0]
                or inputs["newly_timed_slots"] != list(range(1, 10))
                or inputs["timings_per_successful_slot"] != 1
                or inputs["tokens"] != 128 or inputs["warmup"] != 4
                or not inputs["no_new_ar"] or inputs["carry_receipt"] != carry_receipt
                or inputs["input_tokens"] != [[list(records[k][0]) for k in s] for s in slots]):
            raise ValueError("Continuation sampling or timing contract changed")
        for name in ("native_profile", "compatibility_repair", "graph_prerequisite_repair",
                     "declared_runner_overrides", "gpu_uuid"):
            if setup[name] != carry_setup[name]:
                raise ValueError("Continuation changed "+name)
        if (setup["source"] != receipt["identity"]["execution_source"]
                or setup["native_source"]["manifest_sha256"] !=
                    carry_setup["native_source"]["manifest_sha256"]
                or setup["generation_options"] != carry_options
                or setup["bank_sha256"] != first["bank_sha256"]):
            raise ValueError("Continuation source, bank or generation settings changed")
        binding = json.loads(files[f"slot-{slot:02d}/binding.json"])
        reference = control(records, case, slot)
        if (binding["slot"] != slot or binding["samples"] != list(case)
                or binding["common_ar"] != reference
                or binding["setup_sha256"] != digest(setup)):
            raise ValueError("Continuation AR/input binding changed")
        result = decode_json_bytes("result.json.gz", files[f"slot-{slot:02d}/result.json.gz"])
        matched = result["output_ids"] == reference["output_ids"]
        if (result["slot"] != slot or result["timed_executions"] != 1
                or len(result["output_ids"]) != 128
                or result["output_sha256"] != digest(result["output_ids"])
                or result["matches_common_ar"] != matched
                or result["status"] != ("matched" if matched else "unclassified_token_mismatch")
                or result["seconds"] <= 0
                or result["tokens_per_second"] != 128/result["seconds"]):
            raise ValueError("Continuation output/timing does not recompute")
        rows.append(dict(slot=slot, carried=False, status=result["status"],
            seconds=result["seconds"], tokens_per_second=result["tokens_per_second"],
            archive_sha256=receipt["sha256"],
            first_output_difference=next((dict(index=i, native=a, ar=b)
                for i, (a, b) in enumerate(zip(result["output_ids"],
                    reference["output_ids"], strict=True)) if a != b), None),
            external_gpu_pids_before=result["external_gpu_pids_before"],
            external_gpu_pids_after=result["external_gpu_pids_after"]))
    for path in sorted(directory.glob("native-b1-attempt-*.json")):
        receipt = read_json(path)
        files = contents(directory/receipt["archive"], receipt)
        failures.extend(json.loads(raw) for name, raw in files.items()
                        if name.endswith("/failure.json"))
    controls = {method: [] for method in METHODS}
    for slot, case in enumerate(slots):
        receipt = read_json(BASE/f"independent-b1-slot-{slot:02d}.json")
        files = contents(BASE/receipt["archive"], receipt)
        reference = control(records, case, slot)
        binding = sealed("binding.json", files["repo/results/h80064/independent-b1/binding.json"])
        for method in METHODS:
            arm = sealed("arm.json.gz",
                files[f"repo/results/h80064/independent-b1/slot-{slot:02d}/{method}.json.gz"])
            validate_arm(arm, case, records, 128, slot, False)
            if (arm["sequences"] != [reference["output_ids"]]
                    or arm["key"]["binding_sha256"] != digest(binding)):
                raise ValueError("Archived control differs from common AR")
            controls[method].append(arm["timing"]["batch_seconds"])
    complete = len(rows) == 10 and not failures
    matched = all(r["status"] == "matched" for r in rows)
    selected = [r["slot"] for r in rows]
    rates = {method: 128*len(rows)/sum(seconds[s] for s in selected)
             for method, seconds in controls.items()}
    rates["native_mfh_compatibility"] = 128*len(rows)/sum(r["seconds"] for r in rows)
    return dict(kind="native-mfh-original-b1-quota-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), frozen_plan_sha256=ORIGINAL_FROZEN_SHA,
        formal64=False, shared_batch_port=False, exact_author_configuration=False,
        complete=complete, all_outputs_match=matched,
        matched_groups=sum(r["status"] == "matched" for r in rows),
        unclassified_mismatch_groups=sum(r["status"] != "matched" for r in rows),
        kernel_drift_established=False, expected_groups=10,
        completed_groups=len(rows), carried_groups=1, newly_timed_groups=len(rows)-1,
        missing_slots=sorted(set(range(10))-set(selected)), failures=failures, rows=rows,
        aggregation="sum(output_tokens)/sum(batch_seconds), identical selected slots",
        selected_slot_tokens_per_second=rates,
        complete_quota_tokens_per_second=rates if complete and matched else None,
        observed_external_gpu_processes=[r for r in rows if
            r["external_gpu_pids_before"] or r["external_gpu_pids_after"]],
        goal_complete=False)


def main():
    report = audit()
    target = DIRECTORY/"b1-completion"
    target.mkdir(exist_ok=True)
    write_json(target/"audit.json", report)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rates = report["selected_slot_tokens_per_second"]
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.barh(list(rates), list(rates.values()))
    if not report["all_outputs_match"]:
        bars[-1].set_hatch("//")
        bars[-1].set_color("#b87532")
    ax.set_xlabel("Output tokens / second (total tokens / total time)")
    ax.set_title(f"Huginn H800, original B1 slots: {report['completed_groups']}/10")
    fig.tight_layout()
    fig.savefig(target/"throughput.svg")
    plt.close(fig)
    rows = "".join(f"<tr><td>{escape(k)}</td><td>{v:.3f}</td></tr>"
                   for k, v in rates.items())
    differences = "".join(f"<tr><td>{r['slot']:02d}</td><td>{escape(r['status'])}</td>"
        f"<td>{escape(str(r.get('first_output_difference')))}</td></tr>" for r in report["rows"])
    (target/"report.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Huginn H800 原生MFH B1配额</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px}}
td,th{{padding:8px;border:1px solid #ccd}}table{{border-collapse:collapse}}img{{max-width:100%}}</style>
<h1>原冻结B1配额：{report['completed_groups']}/10</h1>
<p>复用已资格通过的slot-00，其余9组各执行一次。输出128，warmup4排除，
同物理GPU、共同SGLang AR，无新抽样或AR复测。完整配额：{report['complete']}；
所有已完成输出匹配：{report['all_outputs_match']}。</p>
<p>完整匹配{report['matched_groups']}批，未分类token差异{report['unclassified_mismatch_groups']}批。
MFH斜线柱表示含未分类差异的原始观测吞吐，尚未证明这些差异来自kernel精度，
不能当作正确性已通过的速度或SOTA证据。first difference使用从0开始的输出位置。</p>
<p>MFH为三项显式兼容设置的原生单请求外部面板；不是共享batch移植、全64批结果
或完全原样作者配置。forest_full包含单独归因的shared-coda设计。
图表只比较相同已完成slot，未完成时不得称完整档位结果；单次计时不建立稳健SOTA。</p>
<img src="throughput.svg" alt="同输入吞吐比较">
<table><tr><th>方法</th><th>输出token/s</th></tr>{rows}</table>
<h2>逐批输出检查</h2><table><tr><th>slot</th><th>状态</th><th>首次差异</th></tr>{differences}</table>
<p><a href="audit.json">逐组审计与失败原始信号</a> ·
<a href="group-archives/">不可变证据</a> · <a href="../README.md">协议</a></p></html>""")
    print(json.dumps({k:report[k] for k in
        ("complete", "completed_groups", "all_outputs_match", "selected_slot_tokens_per_second")}))


if __name__ == "__main__":
    main()
