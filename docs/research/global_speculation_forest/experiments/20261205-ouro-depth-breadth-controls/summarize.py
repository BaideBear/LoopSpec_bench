"""Independently reopen a three-slot development screen; never claim full64."""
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
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.run_ouro_depth_breadth_controls import ORDER, profiles_for

HERE = Path(__file__).resolve().parent
SOURCE = "20b22108727b92df6e33d4100cf3f9eacb697539"
PLAN_SHA = "e63b2c0f1f28dbadfed54d30181dee2b9035b7a477287b7a1358ee9f20644fd5"
ARCHIVE = ROOT/"docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
FROZEN = ROOT/"docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
ORIGINAL = HERE.parent/"20261204-frozen64-ouro14-d1-historical"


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
            original = unseal(ORIGINAL/f"b{batch}.json.gz")["cell"]
            records, cases = paired64.load_cases(matrix, assets, None, "ouro-1.4b", "historical", batch)
            slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), matrix,
                "ouro-1.4b", "historical", batch, records, cases)
            assert digest(slots) == original["slots_sha256"]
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
            assert source_hash("scripts/run_ouro_depth_breadth_controls.py") == packet["control_definition_sha256"]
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
            for name in ("forest","r12_single","r12_all","depth_breadth"):
                state = arms[name]["forest"]
                audit_load_control(state,batch)
                if name in ("r12_single","r12_all"):
                    assert tuple(state["draft_depths"]) == (1,2)
                    assert all(int(d) in (1,2) for counts in state["generation"].values() for d in counts)
                if name == "depth_breadth":
                    trace = state["depth_control"]["transitions"]
                    assert trace and trace[0]["step"] == 0
                    assert state["depth_control"]["logical_prepares"] == state["steps"]
                    for i,t in enumerate(trace):
                        end = trace[i+1]["step"] if i+1<len(trace) else state["steps"]
                        assert 0 <= t["step"] < end <= state["steps"] and 1 <= t["active"] <= batch
                        assert tuple(t["draft_depths"]) == ((1,2) if t["active"] <= 2 else (1,2,3))
            audit_allocator_placement(dict(canonical_free_slots=True, arms=arms))
            rate = {n: a["output_tokens"]/a["batch_seconds"] for n, a in arms.items()}
            best = max(ORDER[:10], key=rate.get)
            for name in ORDER:
                a = arms[name]
                rows.append(dict(batch=batch, method=name, tokens_per_second=rate[name],
                    speedup_vs_ar=rate[name]/rate["ar"],
                    relative_to_selected_reference=rate[name]/rate[best],
                    selected_reference=best, relative_to_original_forest=rate[name]/rate["forest"],
                    actual_loop_rows=a["loop_rows"], core_forwards=a["recurrent_forwards"],
                    gamma=4*a["decoded_tokens"]/a["loop_steps"], exact=True))
            coverage.append(dict(batch=batch, status=packet["status"], timed_arms=15,
                result_sha256=sha256_file(HERE/f"b{batch}.json.gz"),
                cost_approximation=packet["packloop_costs"]["differing_fields"]))
    if len(available) == 3:
        terminal = read_json(HERE/"terminal-matrix.json")
        assert terminal["stage"] == "complete" and len(terminal["terminal"]) == 3
        assert all(t["accepted"] and t["returncode"] == 0 for t in terminal["terminal"])
        proof = read_json(HERE/"terminal-backup.json")
        assert proof["readback_verified"] and proof["sha256"] == proof["readback_sha256"]
    audit = dict(role="observed_slot0_depth_breadth_development", formal_groups=0,
        completed_groups=len(available), planned_groups=3, timed_arms=len(rows),
        missing_batches=[b for b in (1,16,64) if b not in available],
        source=SOURCE, plan_sha256=PLAN_SHA, coverage=coverage, all_outputs_exact=True,
        goal_complete=False,limitations=["Three previously observed historical slot0 batches, not full64",
            "Same depth/breadth candidate across tiers; no post-hoc best-point splice",
            "PackLoop original cost transfer remains approximate; no new calibration",
            "Initial short-ref setup assertion failed before tests or GPU admission; log preserved"])
    (HERE/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    with (HERE/"metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    plot_methods = ('ar', 'loopcache1', 'packloop', 'forest', 'r12_single', 'r12_all',
                    'depth_breadth', 'linear_split')
    for name in plot_methods:
        data = [r for r in rows if r["method"] == name]
        for ax, field in zip(axes, ("tokens_per_second", "relative_to_selected_reference")):
            ax.plot([r["batch"] for r in data], [r[field] for r in data],
                    "o--" if name in ORDER[11:] else "o-", label=name)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 16, 64], ["1", "16", "64"])
        ax.set_xlabel("Batch size")
        ax.grid(alpha=.2)
    axes[0].set_title("Output tokens / second")
    axes[1].set_title("Relative to strongest selected reference")
    axes[1].axhline(1, color="black", ls="--")
    axes[0].legend(fontsize=7)
    fig.suptitle("Ouro depth/breadth controls: observed slot0, not full64")
    fig.savefig(HERE/"performance.png", dpi=140)
    plt.close(fig)
    table = "".join(f'<tr><td>{r["batch"]}</td><td>{r["method"]}</td>'
        f'<td>{r["tokens_per_second"]:.3f}</td><td>{r["relative_to_selected_reference"]:.4f}</td>'
        f'<td>{r["actual_loop_rows"]}</td></tr>' for r in rows)
    (HERE/"report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Ouro 深度与宽度对照</title>'
        '<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;line-height:1.6}'
        'img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}</style>'
        '<h1>Ouro 深度与宽度联动</h1><p>原冻结historical slot0，B1/B16/B64各一次，每档15臂，'
        '共同SGLang AR、九基线、原Forest、静态R12 single/all、在线联动及linear split。'
        '128输出token，warmup生成4个token并排除计时。这是开发筛选，不是完整64次结论。</p>'
        '<p>只画已收回且通过审计的终态，缺失档见audit；PackLoop使用原跨卡成本，未重新校准。'
        '在线规则A≤2为R12/N16/Top2/Q4，较高负载回退R123窄链。</p><img src="performance.png">'
        '<table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对最强参考（含AR）</th>'
        '<th>实际行</th></tr>'+table+'</table><p><a href="audit.json">审计</a> · '
        '<a href="metrics.csv">CSV</a> · <a href="README.md">预声明与限制</a></p></html>')
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
