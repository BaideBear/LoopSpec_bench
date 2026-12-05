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
from scripts.audit_forest_probe import audit_allocator_placement
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.run_ouro_gap_controls import ORDER, profiles_for

HERE = Path(__file__).resolve().parent
SOURCE = "17d195500e744a6f382d9e13de1f8b2abcff4a7a"
PLAN_SHA = "09ea117142675b377cffb9c1054e3df1ae52b5c819353d2f6691464e76773c3d"
ARCHIVE = ROOT/"docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
FROZEN = ROOT/"docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
ORIGINAL = HERE.parent/"20261204-frozen64-ouro14-d1-historical"


def source_hash(path):
    return sha256(subprocess.check_output(
        ["git", "-C", str(ROOT), "show", SOURCE+":"+path])).hexdigest()


def main():
    assert sha256_file(FROZEN) == ORIGINAL_FROZEN_SHA
    assert sha256_file(HERE/"candidate-plan.json.gz") == PLAN_SHA
    backup = read_json(HERE/"backup.json")
    assert backup["readback_verified"] and backup["sha256"] == backup["readback_sha256"]
    assert backup["role"] == "retrospective_backup_not_original_terminal_receipt"
    inventory = read_json(HERE/"retrospective-inventory.json")
    assert inventory["original_process_exit_code"] is None
    assert inventory["original_terminal_driver_receipt"] is False
    for cell in inventory["cells"]:
        assert sha256_file(HERE/f'b{cell["batch"]}.json.gz') == cell["sha256"]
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
        for batch in (1, 16, 64):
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
            assert source_hash("scripts/run_ouro_gap_controls.py") == packet["control_definition_sha256"]
            summary = paired64.summarize(packet["cases"], [slots[0]], records, 128,
                ORDER[1:], share_prompt_kv=False, require_witnesses=True)
            assert digest(summary) == digest(packet["summary"])
            assert all(v["matched_cases"] == 1 for v in summary["methods"].values())
            arms = packet["cases"][0]["arms"]
            audit_allocator_placement(dict(canonical_free_slots=True, arms=arms))
            rate = {n: a["output_tokens"]/a["batch_seconds"] for n, a in arms.items()}
            best = max(ORDER[:4], key=rate.get)
            for name in ORDER:
                a = arms[name]
                rows.append(dict(batch=batch, method=name, tokens_per_second=rate[name],
                    speedup_vs_ar=rate[name]/rate["ar"],
                    relative_to_selected_reference=rate[name]/rate[best],
                    selected_reference=best, relative_to_original_forest=rate[name]/rate["forest"],
                    actual_loop_rows=a["loop_rows"], core_forwards=a["recurrent_forwards"],
                    gamma=4*a["decoded_tokens"]/a["loop_steps"], exact=True))
            coverage.append(dict(batch=batch, status=packet["status"], timed_arms=8,
                result_sha256=sha256_file(HERE/f"b{batch}.json.gz"),
                cost_approximation=packet["packloop_costs"]["differing_fields"]))
    audit = dict(role="observed_slot0_development_screen", formal_groups=0, completed_groups=3,
        timed_arms=24, source=SOURCE, plan_sha256=PLAN_SHA, coverage=coverage,
        all_outputs_exact=True, goal_complete=False,
        limitations=["Only three already-observed historical slot0 batches",
            "Only selected references, not all nine baselines",
            "No original outer-driver terminal/exit-code receipt",
            "Earlier setup failure logs were not retained; sealed run has no timed interruptions",
            "Relative-gap scoring intentionally changes candidate ranking"])
    (HERE/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    with (HERE/"metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for name in ORDER:
        data = [r for r in rows if r["method"] == name]
        for ax, field in zip(axes, ("tokens_per_second", "relative_to_selected_reference")):
            ax.plot([r["batch"] for r in data], [r[field] for r in data], "o-", label=name)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 16, 64], ["1", "16", "64"])
        ax.set_xlabel("Batch size")
        ax.grid(alpha=.2)
    axes[0].set_title("Output tokens / second")
    axes[1].set_title("Relative to strongest selected reference")
    axes[1].axhline(1, color="black", ls="--")
    axes[0].legend(fontsize=7)
    fig.suptitle("Ouro d1 historical: three development slots, not full64")
    fig.savefig(HERE/"performance.png", dpi=140)
    plt.close(fig)
    table = "".join(f'<tr><td>{r["batch"]}</td><td>{r["method"]}</td>'
        f'<td>{r["tokens_per_second"]:.3f}</td><td>{r["relative_to_selected_reference"]:.4f}</td>'
        f'<td>{r["actual_loop_rows"]}</td></tr>' for r in rows)
    (HERE/"report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Ouro gap 开发对照</title>'
        '<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;line-height:1.6}'
        'img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}</style>'
        '<h1>相对 logit gap：三档均未加速</h1><p>原冻结 historical slot0，B1/B16/B64 各一次，'
        '每档共同 SGLang AR、三个参考和四个候选。128 输出 token，warmup 为 4 输出 token。'
        '全部输出精确匹配 AR；这里只是开发筛选，不能形成全基线或正式64次结论。</p>'
        '<p>相对分数改变排序，属于算法变体。PackLoop 使用原跨卡成本，未重新校准。'
        '原外层退出码未保存；事后封存不能补造该证据。</p><img src="performance.png">'
        '<table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对所选最强参考</th>'
        '<th>实际行</th></tr>'+table+'</table><p><a href="audit.json">审计</a> · '
        '<a href="metrics.csv">CSV</a> · <a href="README.md">限制和证据</a></p></html>')
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
