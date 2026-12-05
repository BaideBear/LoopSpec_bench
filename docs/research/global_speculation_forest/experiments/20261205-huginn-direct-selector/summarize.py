"""Audit equal-behavior selection implementations and their actual net throughput."""
import base64
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import markdown

from bench.common import ROOT, digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_forest_probe import audit_allocator_placement, audit_load_control
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.run_huginn_attribution_controls import common_geometry, profiles_for
from scripts.run_huginn_stage_budget_controls import execution_profiles

HERE = Path(__file__).resolve().parent
SOURCE = "a655354163ea87e3f75889f7f9c0f92507a2afa7"
FROZEN = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
ARCHIVE = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
ATTRIBUTION = HERE.parent / "20261205-huginn-attribution-controls"
GPU = "GPU-58be08bf-a633-ff91-026d-3b66305e451e"


def source_hash(path):
    return sha256(subprocess.check_output(
        ["git", "-C", str(ROOT), "show", SOURCE + ":" + path])).hexdigest()


def main():
    assert sha256_file(FROZEN) == ORIGINAL_FROZEN_SHA
    launch = read_json(HERE / "launch.json")
    assert launch["code_commit"] == SOURCE and launch["gpu_uuid"] == GPU
    assert launch["development_groups"] == 1 and launch["formal_groups"] == 0
    plan = read_json(HERE / "candidate-plan.json.gz")
    assert plan["mixed64_plan_sha256"] == ORIGINAL_FROZEN_SHA
    assert plan["matrix_sha256"] == sha256_file(CONFIG)
    original, = [c for c in plan["cells"] if
                  (c["model"], c["draft"], c["workload"], c["batch"]) ==
                  ("huginn-3.5b", 8, "independent", 64)]
    profiles = execution_profiles(original, protect_paths=True, direct=True)
    path = HERE / "independent-b64.json.gz"
    packet, binding = unseal(path), unseal(HERE / "independent-b64-binding.json")
    assert all(digest(packet[k]) == digest(v) for k, v in binding.items())
    assert packet["code_commit"] == SOURCE and packet["gpu_uuid"] == GPU
    assert packet["original_frozen_sha256"] == ORIGINAL_FROZEN_SHA
    assert packet["candidate_plan_sha256"] == sha256_file(HERE / "candidate-plan.json.gz")
    assert (packet["model"], packet["draft"], packet["target_depth"], packet["workload"],
            packet["batch"], packet["tokens"]) == (
                "huginn-3.5b", 8, 32, "independent", 64, 128)
    assert plan["seed"] == 20261125 and plan["context"] == 2048
    assert packet["formal_groups"] == packet["original_slot"] == 0
    assert packet["warmup_tokens"] == 4 and packet["timed_executions_per_arm"] == 1
    assert not packet["new_calibration"] and not packet["share_prompt_kv"]
    assert packet["common_shared_ar"] and packet["canonical_free_slots"]
    assert not packet["external_baselines_remeasured"] and not packet["interrupted_attempts"]
    assert digest(profiles) == digest(packet["profiles"])
    assert list(profiles) == packet["order"]
    for name, checksum in packet["sources"].items():
        assert source_hash(name) == checksum
    assert source_hash("scripts/run_huginn_stage_budget_controls.py") == packet["control_definition_sha256"]
    job, = launch["jobs"]
    input_path = HERE / "independent-b64-input.json"
    assert sha256_file(input_path) == job["preflight_sha256"]
    preflight = read_json(input_path)
    assert all(digest(packet[k]) == digest(v) for k, v in preflight.items())
    matrix = read_json(CONFIG)
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        assets = Path(temporary)
        with tarfile.open(ARCHIVE) as tar:
            manifest = json.load(tar.extractfile("manifest.json"))
            for checksum, destination in (
                (matrix["canonical"]["sha256"], assets / matrix["canonical"]["path"]),
                (matrix["independent_cohort_sha256"], assets / "cohort.json"),
            ):
                entry, = [r for r in manifest["files"] if r["sha256"] == checksum]
                data = tar.extractfile(entry["path"]).read()
                assert sha256(data).hexdigest() == checksum
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
        records, cases = paired64.load_cases(matrix, assets, assets / "cohort.json",
                                             "huginn-3.5b", "independent", 64)
        slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), matrix,
                                      "huginn-3.5b", "independent", 64, records, cases)
        assert digest(slots) == original["slots_sha256"]
        assert packet["samples"] == list(slots[0])
        assert packet["input_sha256"] == [digest(records[k][0]) for k in slots[0]]
        assert digest(packet["arena"]) == digest(
            common_geometry(original, profiles_for(original), slots, records))
        assert len(packet["cases"]) == 1
        summary = paired64.summarize(packet["cases"], [slots[0]], records, 128,
            list(profiles)[1:], share_prompt_kv=False, require_witnesses=True)
        assert digest(summary) == digest(packet["summary"])
    terminal = read_json(HERE / "independent-b64-terminal.json")
    assert terminal["returncode"] == 0 and terminal["accepted"] and terminal["complete"]
    assert terminal["failure"] is None and terminal["result_sha256"] == sha256_file(path)
    assert terminal["log_sha256"] == sha256_file(HERE / "independent-b64.log")
    assert packet["status"] == "ok"
    assert all(m["matched_cases"] == 1 for m in summary["methods"].values())
    for name in ("independent-b64-backup.json", "terminal-backup.json"):
        proof = read_json(HERE / name)
        assert proof["readback_verified"] and proof["sha256"] == proof["readback_sha256"]
    arms = packet["cases"][0]["arms"]
    assert tuple(arms) == tuple(profiles)
    audit_allocator_placement(dict(canonical_free_slots=True, arms=arms))
    prior = unseal(ATTRIBUTION / "independent-b64.json.gz")
    assert prior["samples"] == packet["samples"] and prior["input_sha256"] == packet["input_sha256"]
    assert prior["arena"] == packet["arena"] and prior["gpu_uuid"] == GPU
    assert prior["backend_hash"] == packet["backend_hash"]
    assert prior["runtime"] == packet["runtime"]
    # Reopen the existing work-signature implementation; no timing is reused.
    spec = importlib.util.spec_from_file_location("attribution_summary", ATTRIBUTION / "summarize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for context in ("shared",):
        assert digest(module.work_signature(arms[context + "_full"])) == digest(
            module.work_signature(prior["cases"][0]["arms"][context + "_metadata_independent"]))
    assert digest(module.work_signature(arms["shared_path_local_reference"])) == digest(
        module.work_signature(arms["shared_path_local_direct"]))
    assert (arms["shared_path_local_reference"]["forest"]["stage_budget"]["counters"] ==
            arms["shared_path_local_direct"]["forest"]["stage_budget"]["counters"])
    archived_path = unseal(HERE.parent / "20261205-huginn-path-budget/independent-b64.json.gz")
    for current, previous in (("shared_path_local_direct", "shared_path_local3"),
                              ("shared_path_global_direct", "shared_path_global3")):
        assert digest(module.work_signature(arms[current])) == digest(
            module.work_signature(archived_path["cases"][0]["arms"][previous]))
    rates = {name: a["output_tokens"] / a["batch_seconds"] for name, a in arms.items()}
    metrics = []
    for name, arm in arms.items():
        context = name.split("_")[0] if name != "ar" else None
        forest = arm.get("forest", {})
        stage = forest.get("stage_budget", {})
        counts = stage.get("counters", {})
        if name != "ar":
            assert digest(forest["config"]) == digest(profiles[name]["config"])
            audit_load_control(forest, 64)
            assert all(not w["outstanding"] and w["executed"] == w["committed"] + w["discarded"]
                       for w in forest["work"].values())
            assert sum(w["executed"] for w in forest["work"].values()) == arm["loop_rows"]
            assert arm["quiet_scheduling"]["window"] == 8
            assert arm["quiet_scheduling"]["coalesced_forwards"] > 0
        if stage:
            assert stage["config"] == profiles[name]["stage_budget"]
            assert counts["paused_row_steps"] > 0
            assert counts["protected_rows_at_decisions"] > 0 and counts["reuse_steps"] > 0
        metrics.append(dict(method=name, tokens_per_second=rates[name],
            speedup_vs_ar=rates[name] / rates["ar"],
            relative_to_full=rates[name] / rates[context + "_full"] if context else 1.,
            relative_to_local3=rates[name] / rates[context + "_path_local_direct"] if context else 1.,
            batch_seconds=arm["batch_seconds"], decode_seconds=arm["decode_seconds"],
            decode_tokens_per_second=arm["decoded_tokens"] / arm["decode_seconds"],
            core_forwards=arm["recurrent_forwards"], actual_loop_rows=arm["loop_rows"],
            coda_rows=arm["physical_readout"]["coda_rows"],
            gamma=32 * arm["decoded_tokens"] / arm["loop_steps"],
            forest_planning_seconds=forest.get("planning_seconds", 0),
            execution_selection_seconds=stage.get("selection_seconds", 0),
            protected_rows_at_decisions=counts.get("protected_rows_at_decisions", 0),
            soft_budget_excess_rows_at_decisions=counts.get("soft_budget_excess_rows_at_decisions", 0),
            paused_row_steps=counts.get("paused_row_steps", 0),
            resumed_nodes=counts.get("resumed_nodes", 0),
            resumed_invested_rows=counts.get("resumed_invested_rows", 0), exact=True))
    with (HERE / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    audit = dict(source=SOURCE, frozen_sha256=ORIGINAL_FROZEN_SHA, gpu_uuid=GPU,
        development_groups=1, formal_groups=0, timed_arms=5, exact_arms=5,
        failures=0, repeated_measurements=0, all_sealed_hashes_verified=True,
        frozen_input_and_source_verified=True, full_controls_match_archived_work=True,
        reference_direct_actual_work_and_decision_counters_identical=True,
        direct_work_matches_archived_semantic_controls=True,
        physical_pause_and_path_protection_exercised=True,
        metadata_coalescing_exercised=True, direct_backup_get_verified=True,
        protected_local_passed_full_control_gate=rates["shared_path_local_direct"] > rates["shared_full"],
        protected_global_passed_full_control_gate=rates["shared_path_global_direct"] > rates["shared_full"],
        global_passed_local_control_gate=rates["shared_path_global_direct"] > rates["shared_path_local_direct"],
        cross_request_gain_established=False,
        goal_complete=False)
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    selected = metrics[1:]
    names = ("full", "local ref", "local direct", "global direct")
    for ax, field, title in zip(axes,
            ("tokens_per_second", "core_forwards", "execution_selection_seconds"),
            ("Output token/s", "Serial core calls", "Execution selection seconds")):
        ax.bar(names, [r[field] for r in selected], color=("#5875a4", "#cc8963", "#6c9b77", "#b55d75"))
        ax.set_ylabel(title)
        ax.tick_params(axis="x", labelrotation=25)
    axes[0].axhline(rates["ar"], linestyle="--", color="gray", label="common SGLang AR")
    axes[0].legend(fontsize=8)
    fig.savefig(HERE / "performance.png", dpi=150)
    plt.close(fig)
    table = "| Arm | token/s | / AR | / full | / direct local | Rows | Core calls | Selection seconds |\n"
    table += "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
    for r in metrics:
        table += (f"| {r['method']} | {r['tokens_per_second']:.3f} | {r['speedup_vs_ar']:.3f}× | "
                  f"{r['relative_to_full']:.4f}× | {r['relative_to_local3']:.4f}× | "
                  f"{r['actual_loop_rows']} | {r['core_forwards']} | {r['execution_selection_seconds']:.4f} |\n")
    local_ratio = rates["shared_path_local_direct"] / rates["shared_full"]
    global_ratio = rates["shared_path_global_direct"] / rates["shared_full"]
    direct_reference = rates["shared_path_local_direct"] / rates["shared_path_local_reference"]
    decision = ("两种direct实现都未超过同轮full，不扩大该配置正式64。" if max(local_ratio, global_ratio) <= 1 else
                "至少一个direct实现单遍超过full；小幅差异仍不建立稳健性或跨请求独立贡献。")
    text = ("# Huginn等行为选择器：净收益检查\n\n"
        "原independent B64 slot0，一组五臂全部匹配共同SGLang AR，无OOM、中断或重跑。"
        "同轮local reference/direct的实际工作、生成、读出和决策计数相同；"
        "direct local/global分别匹配归档相同语义策略的实际工作。"
        "reference逐请求分组也已优化，未让direct独占消除全批重复扫描的机会。\n\n"
        + table + "\nlocal direct/reference为"
        f"{direct_reference:.4f}，local direct/full为{local_ratio:.4f}，"
        f"global direct/full为{global_ratio:.4f}。"
        + decision +
        "实际时间包含选择成本；没有从墙钟扣除计数来推算所谓优化后吞吐。"
        "这是已知开发组、固定臂顺序、warmup4、一次计时，主指标包含prefill；decode另存CSV。"
        "本轮未重测外部算法，不拼接旧面板最快点，不宣称新SOTA。\n\n"
        "[预声明](README.md) · [CSV](metrics.csv) · [审计](audit.json) · "
        "[持久GET收据](terminal-backup.json)\n")
    (HERE / "findings.md").write_text(text)
    image = base64.b64encode((HERE / "performance.png").read_bytes()).decode()
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<title>Huginn等行为选择器</title><style>body{font:16px/1.8 system-ui;max-width:1250px;'
        'margin:40px auto;padding:0 20px}img{max-width:100%}table{border-collapse:collapse}'
        'th,td{border:1px solid #ccd;padding:8px}</style>'
        f'<img src="data:image/png;base64,{image}">'
        + markdown.markdown(text, extensions=["tables"]) + '</html>')
    (HERE / "report.html").write_text(html)
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
