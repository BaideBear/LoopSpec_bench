"""Audit immutable H800 group evidence and render the same fixed64 comparison."""
import base64
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
import html
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from bench.common import ROOT, decode_json_bytes, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import CONFIG
from scripts.run_forest_mixed64 import protected_execution_cell

STUDY = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-h800-fixed64"
SOURCE = "2e937e2127a4cb9a498aa5651281098bd25af97d"
FROZEN_SHA = "1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc"
FROZEN = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
INPUT_ARCHIVE = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
BATCHES = (1, 2, 4, 8, 16, 32, 64)
QUOTAS = dict(zip(BATCHES, (10, 10, 10, 10, 9, 9, 6), strict=True))
BASELINES = ("wavefront", "loopspec", "loopspec_dual", "copyloop",
             "loopcache1", "loopcache2", "loopcache3", "loopfill", "packloop")
METHODS = ("ar", *BASELINES, "forest_full", "forest")


def archive_files(path):
    with tarfile.open(path) as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        if len({m.name for m in members}) != len(members):
            raise ValueError("Duplicate archive members")
        files = {m.name: tar.extractfile(m).read() for m in members}
    manifest = json.loads(files["manifest.json"])
    for member in manifest["files"]:
        raw = files[member["path"]]
        if len(raw) != member["bytes"] or sha256(raw).hexdigest() != member["sha256"]:
            raise ValueError("Archived evidence member differs")
    return files, manifest


def sealed(files, name):
    packet = decode_json_bytes(name, files[name])
    checksum = packet.pop("payload_sha256", None)
    if checksum != _payload_digest(packet):
        raise ValueError("Checkpoint payload checksum differs")
    return packet


@cache
def source_hash(path):
    return sha256(subprocess.check_output(["git", "-C", str(ROOT), "show",
                                           SOURCE + ":" + path])).hexdigest()


def audit():
    if sha256(FROZEN.read_bytes()).hexdigest() != FROZEN_SHA:
        raise ValueError("Original fixed64 plan bytes differ")
    terminal_receipt = read_json(STUDY / "terminal-receipt.json")
    terminal_path = STUDY / terminal_receipt["archive"]
    assert sha256(terminal_path.read_bytes()).hexdigest() == terminal_receipt["sha256"]
    terminal, _ = archive_files(terminal_path)
    recovery = json.loads(terminal["recovery/independent-b32/status.json"])
    assert recovery["stage"] == "complete" and recovery["returncode"] == 0
    assert recovery["saved_files_unchanged"] and recovery["groups"] == 9
    saved_before = json.loads(terminal["recovery/independent-b32/saved-before.json"])
    launch = json.loads(terminal["launch.json"])
    assert launch["code_commit"] == SOURCE and launch["frozen_plan_sha256"] == FROZEN_SHA
    assert launch["planned_groups"] == 64 and launch["planned_timed_arms"] == 768
    assert launch["tokens"] == 128 and launch["timings_per_arm_group"] == 1
    assert launch["tensor_parallelism"] == 1 and not launch["gpu_holders_allowed"]
    assert launch["hardware"] == "NVIDIA H800 PCIe" and not launch["new_calibration"]
    jobs = {job["batch"]: job for job in launch["jobs"]}
    final = {b: sealed(terminal, str(Path(j["output"]).relative_to(
        "/data0/gs/LoopSpec_bench_H800_20261205") / "result.json.gz")) for b, j in jobs.items()}
    checked, metrics, identities, bindings = [], [], set(), {}
    matrix = read_json(CONFIG)
    expected_sources = set(subprocess.check_output(["git", "-C", str(ROOT),
        "ls-tree", "-r", "--name-only", SOURCE, "bench/recurrent"], text=True).splitlines())
    expected_sources = {p for p in expected_sources if Path(p).parent.as_posix() == "bench/recurrent"
                        and p.endswith(".py")}
    with tempfile.TemporaryDirectory() as temporary:
        assets = Path(temporary)
        with tarfile.open(INPUT_ARCHIVE) as tar:
            manifest = json.load(tar.extractfile("manifest.json"))
            for checksum, path in ((matrix["canonical"]["sha256"], assets / matrix["canonical"]["path"]),
                                   (matrix["independent_cohort_sha256"], assets / "cohort.json")):
                entry, = [m for m in manifest["files"] if m["sha256"] == checksum]
                raw = tar.extractfile(entry["path"]).read()
                assert sha256(raw).hexdigest() == checksum
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        frozen = {}
        for batch in BATCHES:
            records, cases = paired64.load_cases(matrix, assets, assets / "cohort.json",
                                                 "huginn-3.5b", "independent", batch)
            slots = paired64.frozen_slots((FROZEN, FROZEN_SHA), matrix, "huginn-3.5b",
                                          "independent", batch, records, cases)
            assert len(slots) == QUOTAS[batch]
            frozen[batch] = records, slots
        for receipt_path in sorted((STUDY / "group-archives").glob("independent-b*-slot-*.json")):
            receipt = read_json(receipt_path)
            path = receipt_path.parent / receipt["archive"]
            assert receipt["readback_verified"] and sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
            files, manifest = archive_files(path)
            identity = manifest["identity"]
            assert identity == receipt["identity"]
            batch, slot = identity["batch"], int(identity["slot"].removeprefix("slot-"))
            assert (batch, slot) not in identities
            identities.add((batch, slot))
            assert identity["execution_source"] == SOURCE and identity["frozen_plan_sha256"] == FROZEN_SHA
            job = jobs[batch]
            prefix = str(Path(job["output"]).relative_to("/data0/gs/LoopSpec_bench_H800_20261205"))
            binding = sealed(files, prefix + "/binding.json")
            assert binding["code_commit"] == SOURCE and binding["original_frozen_sha256"] == FROZEN_SHA
            assert binding["runner_sha256"] == source_hash("scripts/run_forest_mixed64.py")
            assert set(binding["sources"]) == expected_sources
            assert all(source_hash(p) == value for p, value in binding["sources"].items())
            assert binding["canonical_free_slots"] and binding["original_inputs_unchanged"]
            assert binding["timed_executions_per_successful_arm"] == 1
            assert binding["gpu_uuid"] == final[batch]["gpu_uuid"]
            assert binding["plan_sha256"] == launch["candidate_plan_sha256"]
            records, slots = frozen[batch]
            plan_name, = [name for name in files if name.endswith("candidate-plan.json.gz")]
            assert sha256(files[plan_name]).hexdigest() == binding["plan_sha256"]
            plan = decode_json_bytes(plan_name, files[plan_name])
            original, = [c for c in plan["cells"] if (c["model"], c["draft"], c["workload"], c["batch"])
                          == ("huginn-3.5b", 8, "independent", batch)]
            assert digest(binding["cell"]) == digest(protected_execution_cell(original, 64)) == job["cell_sha256"]
            assert binding["cell"]["samples"] == [list(s) for s in slots]
            complete = sealed(files, prefix + f"/slot-{slot:02d}/complete.json.gz")
            assert complete["binding_sha256"] == digest(binding)
            row = complete["row"]
            assert digest(row) == digest(final[batch]["cases"][slot])
            valid = paired64.verify_slot(row, slots[slot], records, 128, slot, METHODS[1:],
                                          share_prompt_kv=False, require_witnesses=True)
            for method in METHODS:
                name = prefix + f"/slot-{slot:02d}/{method}.json.gz"
                checkpoint = sealed(files, name)
                assert checkpoint["key"]["binding_sha256"] == digest(binding)
                assert checkpoint["key"]["arm"] == method and checkpoint["key"]["slot"] == slot
                assert digest(checkpoint["timing"]) == digest(row["arms"][method])
                assert [digest(tokens) for tokens in checkpoint["sequences"]] == [
                    r["output_sha256"] for r in checkpoint["timing"]["requests"]]
                if method != "ar":
                    assert (checkpoint["sequences"] == sealed(files, prefix + f"/slot-{slot:02d}/ar.json.gz")["sequences"]) == valid[method]
                if batch == 32 and f"slot-{slot:02d}/{method}.json.gz" in saved_before:
                    assert sha256(files[name]).hexdigest() == saved_before[f"slot-{slot:02d}/{method}.json.gz"]
                arm = row["arms"][method]
                metrics.append(dict(batch=batch, slot=slot, method=method,
                    output_tokens=arm["output_tokens"], seconds=arm["batch_seconds"],
                    loop_rows=arm["loop_rows"], loop_steps=arm["loop_steps"],
                    matched_to_ar=method == "ar" or valid[method],
                    potential_external_gpu_contention=batch in (2, 8)))
            checked.append(dict(batch=batch, slot=slot, archive_sha256=receipt["sha256"],
                                all_outputs_match=all(valid.values())))
            bindings[batch] = binding
    counts = Counter(row["batch"] for row in checked)
    assert dict(counts) == QUOTAS
    for batch, result in final.items():
        assert result["status"] == "ok" and result["code_commit"] == SOURCE
        assert result["gpu_uuid"] == bindings[batch]["gpu_uuid"]
        assert all(digest(result[k]) == digest(value) for k,value in bindings[batch].items())
        records, slots = frozen[batch]
        summary = paired64.summarize(result["cases"], slots, records, 128, METHODS[1:],
                                      share_prompt_kv=False, require_witnesses=True)
        assert digest(summary) == digest(result["summary"])
    return dict(source=SOURCE, frozen_plan_sha256=FROZEN_SHA, groups=len(checked),
                arms=len(metrics), counts_by_batch=counts, all_outputs_match=all(r["all_outputs_match"] for r in checked),
                input_source_baseline_bindings_verified=True,
                final_cell_summaries_recomputed=True, b32_saved_files_unchanged=True,
                gpu_uuids={b:binding["gpu_uuid"] for b,binding in bindings.items()},
                clean_hardware_comparison=False, contention_risk_batches=[2,8],
                panel_complete=True, goal_complete=False, checked=checked), metrics


def main():
    audit_result, metrics = audit()
    write_json(STUDY / "audit.json", audit_result)
    write_json(STUDY / "group-metrics.json", metrics)
    grouped = defaultdict(list)
    for row in metrics:
        grouped[row["batch"], row["method"]].append(row)
    summaries = []
    for batch in BATCHES:
        rates = {method:sum(r["output_tokens"] for r in grouped[batch,method]) /
                         sum(r["seconds"] for r in grouped[batch,method]) for method in METHODS}
        strongest = max(BASELINES, key=lambda m: rates[m])
        summaries.append(dict(batch=batch, groups=QUOTAS[batch], tokens_per_second=rates,
            strongest_reference=strongest, forest_vs_strongest=rates["forest"]/rates[strongest],
            full_vs_strongest=rates["forest_full"]/rates[strongest],
            forest_vs_full=rates["forest"]/rates["forest_full"],
            contention_risk=batch in (2,8)))
    write_json(STUDY / "comparison.json", dict(aggregation="sum(output_tokens)/sum(inclusive_seconds)",
        batches=summaries, panel_complete=True, external_native_sota_claim=False,
        cross_hardware_causal_claim=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(14,5),layout="constrained")
    palette = plt.get_cmap("tab20")
    for index, method in enumerate(METHODS):
        ys = [r["tokens_per_second"][method] for r in summaries]
        style = dict(marker="o",label=method,color=palette(index),
                     linewidth=2.5 if method in ("forest", "forest_full", "ar") else 1.2)
        axes[0].plot(BATCHES, ys, **style)
        axes[1].plot(BATCHES, [y/r["tokens_per_second"]["ar"] for y,r in zip(ys,summaries,strict=True)],
                     **style)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, labels=[str(b) for b in BATCHES])
        ax.set_xlabel("Batch size")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Output tokens/s, inclusive")
    axes[1].set_ylabel("Throughput / same-card SGLang AR")
    axes[1].legend(fontsize=8,ncol=2)
    fig.suptitle("Huginn H800 fixed64 — B2/B8 have potential external GPU contention")
    fig.savefig(STUDY / "batch-comparison.png",dpi=150)
    plt.close(fig)
    image=base64.b64encode((STUDY/"batch-comparison.png").read_bytes()).decode()
    parts=['<!doctype html><meta charset="utf-8"><title>Huginn H800 fixed64</title>',
        '<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 24px}td,th{padding:7px;border:1px solid #ddd}table{border-collapse:collapse}img{width:100%}.notice{background:#fff0d4;padding:16px}</style>',
        '<h1>Huginn H800：64/64批、768个计时臂已核验</h1>',
        '<p>固定原输入、每臂一次、128输出/请求；所有输出匹配同卡SGLang AR。两个独立TP1副本分担档位，不相加两卡吞吐。图中为输出总数÷inclusive总墙钟。</p>',
        '<p class="notice">B2/B8存在外部GPU并发干扰风险，重叠区间未完全重建。保留结果并明确标记，不能宣称无干扰硬件对比。PackLoop沿用已披露的A800成本输入。组合候选包含shared coda，收益不能全部归于剪枝；本面板不是对所有原生实现的SOTA证明。</p>',
        '<p>B32原SIGKILL保留；原卡续跑成功，所有已保存臂逐字节未变。容量失败与CUDA OOM不填0×。完整终态和每组原始证据均已线上归档，并有独立n32副本。</p>',
        f'<img src="data:image/png;base64,{image}" alt="Batch throughput and AR speedup">',
        '<table><tr><th>B</th><th>组数</th><th>最强原参考</th><th>参考 token/s</th><th>full token/s</th><th>forest token/s</th><th>forest /参考</th><th>注意</th></tr>']
    for row in summaries:
        rates=row["tokens_per_second"]
        parts.append(f'<tr><td>{row["batch"]}</td><td>{row["groups"]}</td><td>{row["strongest_reference"]}</td><td>{rates[row["strongest_reference"]]:.3f}</td><td>{rates["forest_full"]:.3f}</td><td>{rates["forest"]:.3f}</td><td>{row["forest_vs_strongest"]:.4f}</td><td>{"并发风险" if row["contention_risk"] else "原始测时"}</td></tr>')
    parts.extend(['</table><h2>逐档完整数据</h2><pre>'+html.escape(json.dumps(summaries,indent=2))+'</pre>',
                  '<p><a href="audit.json">核验</a> · <a href="comparison.json">汇总</a> · <a href="group-metrics.json">逐组指标</a> · <a href="README.md">合同和限制</a></p>'])
    (STUDY/"report.html").write_text("\n".join(parts)+"\n")
    print(json.dumps(dict(groups=audit_result["groups"],arms=audit_result["arms"],
                          all_outputs_match=audit_result["all_outputs_match"])))


if __name__ == "__main__":
    main()
