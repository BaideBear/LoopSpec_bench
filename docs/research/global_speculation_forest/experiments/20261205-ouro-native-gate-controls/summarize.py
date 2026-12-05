"""Reopen native-gate sealed evidence, checkpoint proofs and all-pass work controls."""
import csv
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench.common import ROOT, digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_costs import comparison_inputs, bind_costs
from bench.recurrent.forest import ForestConfig
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_forest_probe import audit_allocator_placement, audit_load_control
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA, arm_specs, cell_geometry
from scripts.run_ouro_native_gate_controls import ORDER, profiles_for
from scripts.run_shared_a800_cell import stage_failure

HERE = Path(__file__).resolve().parent
SOURCE = "34645cf4f9d428f53acd541bbdfed46b872b4c15"
PLAN_SHA = "eb2279387faa2c22b67285bb1961cf565968e00e97b275c2632854f9b1bf6f2e"
ARCHIVE = ROOT/"docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
FROZEN = ROOT/"docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"


def source_hash(path):
    return sha256(subprocess.check_output(
        ["git", "-C", str(ROOT), "show", SOURCE+":"+path])).hexdigest()


def main():
    assert sha256_file(FROZEN) == ORIGINAL_FROZEN_SHA
    assert sha256_file(HERE/"candidate-plan.json.gz") == PLAN_SHA
    launch = read_json(HERE/"launch.json")
    assert launch["code_commit"] == SOURCE and launch["candidate_plan_sha256"] == PLAN_SHA
    available = [b for b in (1,16,64) if (HERE/f"b{b}.json.gz").exists()]
    assert available, "No sealed cells collected; do not infer performance from launch"
    plan = read_json(HERE/"candidate-plan.json.gz")
    assert plan["code_commit"] == SOURCE and plan["mixed64_plan_sha256"] == ORIGINAL_FROZEN_SHA
    assert plan["matrix_sha256"] == sha256_file(CONFIG)
    assert plan["warmup_tokens_per_arm"] == 4 and plan["timed_executions_per_arm_per_slot"] == 1
    matrix = read_json(CONFIG)
    rows, coverage = [], []
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        assets = Path(temporary)
        with tarfile.open(ARCHIVE) as tar:
            manifest = json.load(tar.extractfile("manifest.json"))
            entry, = [r for r in manifest["files"] if r["sha256"] == matrix["canonical"]["sha256"]]
            raw = tar.extractfile(entry["path"]).read()
            assert sha256(raw).hexdigest() == entry["sha256"]
            path = assets/matrix["canonical"]["path"]
            path.parent.mkdir(parents=True)
            path.write_bytes(raw)
        for batch in available:
            packet = unseal(HERE/f"b{batch}.json.gz")
            binding = unseal(HERE/f"b{batch}-binding.json")
            assert all(digest(packet[k]) == digest(v) for k, v in binding.items())
            assert packet["code_commit"] == SOURCE
            assert packet["gpu_uuid"] == "GPU-58be08bf-a633-ff91-026d-3b66305e451e"
            assert packet["original_frozen_sha256"] == ORIGINAL_FROZEN_SHA
            assert packet["candidate_plan_sha256"] == PLAN_SHA
            assert (packet["model"], packet["draft"], packet["workload"], packet["batch"],
                    packet["tokens"], packet["context"], packet["seed"]) == (
                        "ouro-1.4b", 1, "historical", batch, 128, 2048, 20261125)
            assert packet["formal_groups"] == packet["original_slot"] == 0
            assert packet["timed_executions_per_successful_arm"] == 1
            assert packet["canonical_free_slots"] and not packet["share_prompt_kv"]
            assert packet["status"] == "ok" and not packet["interrupted_attempts"]
            original, = [c for c in plan["cells"] if (c["model"],c["draft"],c["workload"],c["batch"]) ==
                         ("ouro-1.4b",1,"historical",batch)]
            assert digest(original["arms"]) == digest(arm_specs("ouro-1.4b",1,"load_joint16_ouro"))
            records, cases = paired64.load_cases(matrix, assets, None, "ouro-1.4b", "historical", batch)
            slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), matrix,
                "ouro-1.4b", "historical", batch, records, cases)
            assert digest(slots) == original["slots_sha256"]
            assert digest(original["arena"]) == digest(cell_geometry("ouro-1.4b",1,batch,slots,records,128,False,original["arms"]))
            assert packet["samples"] == list(slots[0])
            assert packet["input_sha256"] == [digest(records[k][0]) for k in slots[0]]
            actual, expected = deepcopy(packet["profiles"]), profiles_for(original)
            for profiles in (actual, expected):
                for profile in profiles.values():
                    if "config" in profile:
                        profile["config"] = asdict(ForestConfig(**profile["config"]))
            assert digest(actual) == digest(expected)
            assert digest(packet["arena"]) == digest(original["arena"])
            assert digest(packet["original_arena"]) == digest(original["arena"])
            values, provenance = comparison_inputs(ARCHIVE, original)
            _, transfer = bind_costs(values, packet["packloop_costs"]["actual_identity"],
                original, records, 128, matrix, plan_sha=ORIGINAL_FROZEN_SHA)
            assert digest(dict(provenance, **transfer)) == digest(packet["packloop_costs"])
            for name, checksum in packet["sources"].items():
                assert source_hash(name) == checksum
            assert source_hash("scripts/run_ouro_mid_controls.py") == packet["runner_sha256"]
            assert source_hash("scripts/run_ouro_native_gate_controls.py") == packet["control_definition_sha256"]
            summary = paired64.summarize(packet["cases"], [slots[0]], records, 128,
                ORDER[1:], share_prompt_kv=False, require_witnesses=True)
            assert digest(summary) == digest(packet["summary"])
            assert all(v["matched_cases"] == 1 for v in summary["methods"].values())
            terminal = read_json(HERE/f"b{batch}-terminal.json")
            assert terminal["returncode"] == 0 and terminal["accepted"] and terminal["complete"]
            assert terminal["result_sha256"] == sha256_file(HERE/f"b{batch}.json.gz")
            backup = read_json(HERE/f"b{batch}-backup.json")
            assert backup["readback_verified"] and backup["sha256"] == backup["readback_sha256"]
            arms = packet["cases"][0]["arms"]
            base_arm = arms["forest_unit_fast"]
            proof = None
            for name, threshold in (("gate0", 0), ("gate01", .1), ("gate05", .5)):
                item = arms[name]
                gate = item["native_gate_readout"]
                assert gate["threshold"] == threshold
                assert gate["eligible_checkpoints"] == [1, 2] and gate["protected_checkpoints"] == [3, 4]
                assert gate["calls"] > 0 and gate["eligible"] > 0
                assert 0 <= gate["deferred"] <= gate["eligible"]
                assert gate["requested_readout_rows"]-gate["executed_readout_rows"] == gate["deferred"]
                assert gate["calibrated_acceptance_probability"] is False
                current = gate["provenance"]
                assert current["exact_loaded_tensor_match"] is True
                assert set(current["tensor_sha256"]) == {"weight", "bias"}
                if proof is not None:
                    assert digest(current) == digest(proof)
                proof = current
                counts = item["forest"]["native_gate_feedback"]
                assert sum(c["received"] for c in counts.values()) == gate["deferred"]
                assert all(0 <= c["settled_same_step"] <= c["received"] for c in counts.values())
                assert all(not w["outstanding"] and w["executed"] == w["committed"]+w["discarded"]
                           for w in item["forest"]["work"].values())
                if name == "gate0":
                    assert gate["deferred"] == 0
                    for field in ("recurrent_forwards", "loop_rows", "loop_steps", "decoded_tokens"):
                        assert item[field] == base_arm[field], "All-pass changed actual work"
                    for field in ("work", "generation"):
                        assert digest(item["forest"].get(field)) == digest(base_arm["forest"].get(field))
            audit_allocator_placement(dict(canonical_free_slots=True, arms=arms))
            rate = {n: a["output_tokens"]/a["batch_seconds"] for n, a in arms.items()}
            best = max(ORDER[:10], key=rate.get)
            for name in ORDER:
                a = arms[name]
                rows.append(dict(batch=batch, method=name, tokens_per_second=rate[name],
                    speedup_vs_ar=rate[name]/rate["ar"],
                    relative_to_selected_reference=rate[name]/rate[best],
                    selected_reference=best, relative_to_unit_fast=rate[name]/rate["forest_unit_fast"],
                    actual_loop_rows=a["loop_rows"], core_forwards=a["recurrent_forwards"],
                    gamma=4*a["decoded_tokens"]/a["loop_steps"], exact=True))
            coverage.append(dict(batch=batch, status=packet["status"], timed_arms=15,
                result_sha256=sha256_file(HERE/f"b{batch}.json.gz"),
                cost_approximation=packet["packloop_costs"]["differing_fields"]))
    terminal = read_json(HERE/"terminal-matrix.json")
    assert terminal["stage"] in ("complete", "complete_with_failures")
    assert len(terminal["terminal"]) == 3
    failures = []
    for item in terminal["terminal"]:
        batch = item["batch"]
        assert item == read_json(HERE/f"b{batch}-terminal.json")
        if batch in available:
            assert item["accepted"] and item["complete"] and item["returncode"] == 0
        else:
            assert not item["accepted"] and not item["complete"] and item["returncode"] != 0
            assert item["result_sha256"] is None
            log = HERE/f"b{batch}.log"
            assert sha256_file(log) == item["log_sha256"]
            assert item["failure"] == stage_failure(log, 0, item["returncode"])
            failures.append(dict(batch=batch, stage="model_load_before_timed_arms",
                                 timed_arms=0, **item["failure"]))
            backup = read_json(HERE/f"b{batch}-backup.json")
            assert backup["readback_verified"] and backup["sha256"] == backup["readback_sha256"]
    assert terminal["stage"] == ("complete_with_failures" if failures else "complete")
    proof = read_json(HERE/"terminal-backup.json")
    assert proof["readback_verified"] and proof["sha256"] == proof["readback_sha256"]
    audit = dict(role="observed_ouro14_slot0_native_gate_development", formal_groups=0,
        completed_groups=len(available), planned_groups=3, timed_arms=len(rows),
        missing_batches=[b for b in (1,16,64) if b not in available],
        terminal_stage=terminal["stage"], failures=failures,
        source=SOURCE, plan_sha256=PLAN_SHA, coverage=coverage, all_outputs_exact=True,
        goal_complete=False,limitations=["Three previously observed historical slot0 batches, not full64",
            "Predeclared native gate 0/.1/.5 with same unit-fast control; no best-point splice",
            "PackLoop original cross-GPU cost transfer approximate; no new calibration"])
    (HERE/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    with (HERE/"metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    plot_methods = ('ar', 'loopcache1', 'packloop', 'forest_unit_fast',
                    'gate0', 'gate01', 'gate05', 'linear_split')
    for name in plot_methods:
        data = [r for r in rows if r["method"] == name]
        for ax, field in zip(axes, ("tokens_per_second", "relative_to_selected_reference")):
            ax.plot([r["batch"] for r in data], [r[field] for r in data],
                    "o--" if name in ORDER[10:] else "o-", label=name)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(available, [str(b) for b in available])
        ax.set_xlabel("Batch size")
        ax.grid(alpha=.2)
    axes[0].set_title("Output tokens / second")
    axes[1].set_title("Relative to strongest selected reference")
    axes[1].axhline(1, color="black", ls="--")
    axes[0].legend(fontsize=7)
    fig.suptitle("Ouro-1.4B native gate Extend/Wait: observed slot0, not full64")
    fig.savefig(HERE/"performance.png", dpi=140)
    plt.close(fig)
    table = "".join(f'<tr><td>{r["batch"]}</td><td>{r["method"]}</td>'
        f'<td>{r["tokens_per_second"]:.3f}</td><td>{r["relative_to_selected_reference"]:.4f}</td>'
        f'<td>{r["actual_loop_rows"]}</td></tr>' for r in rows)
    (HERE/"report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Ouro-1.4B原生gate Extend/Wait对照</title>'
        '<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;line-height:1.6}'
        'img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}</style>'
        '<h1>Ouro-1.4B原生gate Extend/Wait</h1><p>原冻结historical slot0，B1/B16/B64各一次，每档15臂，'
        '共同SGLang AR、九基线、unit fast、原生gate阈值0/.1/.5及linear split。'
        '128输出token，warmup生成4个token并排除计时。这是开发筛选，不是完整64次结论。</p>'
        '<p>gate只在R1/R2 core完成后决定是否执行读出；R3/target不gate。阈值0为all-pass成本控制。'
        '逐臂核验输出、原冻结输入、共同arena、规范KV、源码、真实checkpoint gate weight/bias证明、'
        '实际head行、deferred反馈及终态GET备份。成功计时不等于普遍等价或盲测。</p>'
        '<p>PackLoop沿用原跨卡成本，无新校准。失败分类、原始信号和证据限制见审计。</p><img src="performance.png">'
        '<table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对最强参考（含AR）</th>'
        '<th>实际行</th></tr>'+table+'</table><p><a href="audit.json">审计</a> · '
        '<a href="metrics.csv">CSV</a> · <a href="README.md">预声明与限制</a></p></html>')
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
