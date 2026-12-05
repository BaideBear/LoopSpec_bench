"""Reopen sealed attribution evidence; report paired factors without new timing."""
import csv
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
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_forest_probe import audit_allocator_placement, audit_load_control
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA, arm_specs
from scripts.run_huginn_attribution_controls import CANDIDATE, ORDER, common_geometry, profiles_for

HERE = Path(__file__).resolve().parent
SOURCE = "c5cbf42a51e2a8cf6873dc2e90ae66a1dea5ee8d"
FROZEN = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
ARCHIVE = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
GPU = "GPU-58be08bf-a633-ff91-026d-3b66305e451e"


def source_hash(path):
    return sha256(subprocess.check_output(["git", "-C", str(ROOT), "show", SOURCE + ":" + path])).hexdigest()


def work_signature(arm):
    return dict(
        counters={key: arm[key] for key in ("recurrent_forwards", "loop_rows", "loop_steps",
                                           "decoded_tokens", "output_tokens", "max_width",
                                           "max_forward_requests")},
        readout=arm["physical_readout"],
        forest={key: arm["forest"][key] for key in ("work", "generation", "suffix")},
    )


def main():
    assert sha256_file(FROZEN) == ORIGINAL_FROZEN_SHA
    launch = read_json(HERE / "launch.json")
    assert launch["code_commit"] == SOURCE and launch["gpu_uuid"] == GPU
    assert sha256_file(HERE / "candidate-plan.json.gz") == launch["candidate_plan_sha256"]
    plan = read_json(HERE / "candidate-plan.json.gz")
    assert plan["code_commit"] == SOURCE and plan["mixed64_plan_sha256"] == ORIGINAL_FROZEN_SHA
    assert plan["matrix_sha256"] == sha256_file(CONFIG)
    assert plan["timed_executions_per_arm_per_slot"] == 1 and plan["warmup_tokens_per_arm"] == 4
    matrix = read_json(CONFIG)
    rows, comparisons, coverage, quiet_checks, allocation_checks = [], [], [], [], []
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
        for job in launch["jobs"]:
            key, batch, workload = job["key"], job["batch"], job["workload"]
            path = HERE / (key + ".json.gz")
            if not path.exists():
                failure_path = HERE / (key + "-terminal.json")
                if failure_path.exists():
                    terminal = read_json(failure_path)
                    assert terminal["returncode"] != 0 and not terminal["accepted"]
                    log = HERE / (key + ".log")
                    assert sha256_file(log) == terminal["log_sha256"]
                    from scripts.run_shared_a800_cell import stage_failure
                    assert terminal["failure"] == stage_failure(log, 0, terminal["returncode"])
                    coverage.append(dict(key=key, status="failed", timed_arms=0, failure=terminal["failure"]))
                else:
                    coverage.append(dict(key=key, status="not_collected", timed_arms=0))
                continue
            packet, binding = unseal(path), unseal(HERE / (key + "-binding.json"))
            assert all(digest(packet[k]) == digest(v) for k, v in binding.items())
            assert packet["code_commit"] == SOURCE and packet["gpu_uuid"] == GPU
            assert packet["original_frozen_sha256"] == ORIGINAL_FROZEN_SHA
            assert packet["candidate_plan_sha256"] == launch["candidate_plan_sha256"]
            assert (packet["model"], packet["draft"], packet["target_depth"], packet["workload"],
                    packet["batch"], packet["tokens"], packet["seed"], packet["context"]) == (
                        "huginn-3.5b", 8, 32, workload, batch, 128, 20261125, 2048)
            assert packet["formal_groups"] == packet["original_slot"] == 0
            assert packet["timed_executions_per_successful_arm"] == 1
            assert packet["canonical_free_slots"] and packet["share_prompt_kv"] == (workload == "historical")
            assert not packet["packloop_measured"] and not packet["new_calibration"]
            original, = [c for c in plan["cells"] if
                          (c["model"], c["draft"], c["workload"], c["batch"]) ==
                          ("huginn-3.5b", 8, workload, batch)]
            assert digest(original["arms"]) == digest(arm_specs("huginn-3.5b", 8, CANDIDATE))
            records, cases = paired64.load_cases(matrix, assets,
                assets / "cohort.json" if workload == "independent" else None,
                "huginn-3.5b", workload, batch)
            slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), matrix,
                                          "huginn-3.5b", workload, batch, records, cases)
            assert digest(slots) == original["slots_sha256"] == packet["original_cell_slots_sha256"]
            assert packet["samples"] == list(slots[0])
            assert packet["input_sha256"] == [digest(records[k][0]) for k in slots[0]]
            assert digest(packet["original_arena"]) == digest(original["arena"])
            profiles = profiles_for(original)
            assert digest(packet["profiles"]) == digest(profiles)
            assert digest(packet["arena"]) == digest(common_geometry(original, profiles, slots, records))
            for name, checksum in packet["sources"].items():
                assert source_hash(name) == checksum
            assert source_hash("scripts/run_huginn_attribution_controls.py") == packet["control_definition_sha256"]
            assert not packet["interrupted_attempts"] and len(packet["cases"]) == 1
            summary = paired64.summarize(packet["cases"], [slots[0]], records, 128, ORDER[1:],
                                          share_prompt_kv=packet["share_prompt_kv"], require_witnesses=True)
            assert digest(summary) == digest(packet["summary"])
            terminal = read_json(HERE / (key + "-terminal.json"))
            assert terminal["complete"] and terminal["result_sha256"] == sha256_file(path)
            exact = packet["status"] == "ok" and all(r["matched_cases"] == 1 for r in summary["methods"].values())
            assert terminal["accepted"] == (terminal["returncode"] == 0 and exact)
            proof = read_json(HERE / (key + "-backup.json"))
            assert proof["readback_verified"] and proof["sha256"] == proof["readback_sha256"]
            arms = packet["cases"][0]["arms"]
            assert tuple(arms) == ORDER
            audit_allocator_placement(dict(canonical_free_slots=True, arms=arms))
            rates = {name: arm["output_tokens"] / arm["batch_seconds"] for name, arm in arms.items()}
            for name, arm in arms.items():
                spec = profiles[name]
                if spec["quiet_window"] > 1:
                    assert arm["quiet_scheduling"]["window"] == spec["quiet_window"]
                if name != "ar":
                    assert digest(arm["forest"]["config"]) == digest(spec["config"])
                    audit_load_control(arm["forest"], batch)
                    assert all(not w["outstanding"] and w["executed"] == w["committed"] + w["discarded"]
                               for w in arm["forest"]["work"].values())
                rows.append(dict(workload=workload, batch=batch, method=name,
                    tokens_per_second=rates[name], speedup_vs_ar=rates[name] / rates["ar"],
                    relative_to_original_candidate=rates[name] / rates["shared_metadata_global"],
                    core_forwards=arm["recurrent_forwards"], actual_loop_rows=arm["loop_rows"],
                    coda_rows=arm["physical_readout"]["coda_rows"],
                    vocabulary_rows=arm["physical_readout"]["vocabulary_rows"],
                    gamma=32 * arm["decoded_tokens"] / arm["loop_steps"],
                    planning_seconds=arm.get("forest", {}).get("planning_seconds", 0),
                    exact=exact))
            for cache in ("separate", "shared"):
                for allocation in ("global", "independent"):
                    a, b = f"{cache}_plain_{allocation}", f"{cache}_metadata_{allocation}"
                    same = digest(work_signature(arms[a])) == digest(work_signature(arms[b]))
                    quiet_checks.append(dict(key=key, cache=cache, allocation=allocation,
                                             work_counters_identical=same))
                    comparisons.append(dict(key=key, workload=workload, batch=batch, factor="metadata/plain",
                                            control=cache + "/" + allocation, ratio=rates[b] / rates[a],
                                            work_identical=same))
            for cache in ("separate", "shared"):
                for execution in ("plain", "metadata"):
                    a, b = f"{cache}_{execution}_independent", f"{cache}_{execution}_global"
                    same = digest(work_signature(arms[a])) == digest(work_signature(arms[b]))
                    allocation_checks.append(dict(key=key, cache=cache, execution=execution,
                                                  observed_work_identical=same))
                    comparisons.append(dict(key=key, workload=workload, batch=batch, factor="global/independent",
                                            control=cache + "/" + execution, ratio=rates[b] / rates[a],
                                            work_identical=same))
            for execution in ("plain", "metadata"):
                for allocation in ("global", "independent"):
                    a, b = f"separate_{execution}_{allocation}", f"shared_{execution}_{allocation}"
                    comparisons.append(dict(key=key, workload=workload, batch=batch, factor="shared/separate",
                                            control=execution + "/" + allocation, ratio=rates[b] / rates[a],
                                            work_identical=digest(work_signature(arms[a])) == digest(work_signature(arms[b]))))
            coverage.append(dict(key=key, status=packet["status"], timed_arms=9, exact=exact,
                                 result_sha256=sha256_file(path)))
    assert rows, "No sealed result collected; do not infer performance from a launch"
    for name, data in (("metrics.csv", rows), ("factor-effects.csv", comparisons)):
        with (HERE / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    audit = dict(role="observed_huginn_coda_execution_allocation_factorial", formal_groups=0,
                 source=SOURCE, candidate_plan_sha256=launch["candidate_plan_sha256"],
                 completed_groups=sum(c["timed_arms"] > 0 for c in coverage), planned_groups=6,
                 timed_arms=len(rows), coverage=coverage, all_outputs_exact=all(r["exact"] for r in rows),
                 quiet_work_checks=quiet_checks, allocation_work_checks=allocation_checks,
                 work_identity_scope="GPU aggregate core/readout/per-request work and generation counters; not a full GPU lane/state trace",
                 new_calibration=False, goal_complete=False)
    terminal_path = HERE / "terminal-matrix.json"
    if terminal_path.exists():
        terminal = read_json(terminal_path)
        assert terminal["stage"] in ("complete", "complete_with_failures")
        assert [r["key"] for r in terminal["terminal"]] == launch["order"]
        for r in terminal["terminal"]:
            assert r == read_json(HERE / (r["key"] + "-terminal.json"))
        proof = read_json(HERE / "terminal-backup.json")
        assert proof["readback_verified"] and proof["sha256"] == proof["readback_sha256"]
        audit["complete_queue_and_backup_verified"] = True
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, workload in zip(axes, ("historical", "independent")):
        for method in ORDER:
            data = sorted((r for r in rows if r["workload"] == workload and r["method"] == method),
                          key=lambda r: r["batch"])
            if data:
                ax.plot([r["batch"] for r in data],
                        [r["tokens_per_second"] if r["exact"] else float("nan") for r in data], "o-", label=method)
        ax.set(title=workload, xlabel="Batch size", ylabel="Output tokens / second")
        ax.set_xscale("log", base=2)
        ax.set_xticks((1, 8, 64), ("1", "8", "64"))
        ax.grid(alpha=.2)
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    fig.suptitle("Huginn attribution: observed slot0, one timing per arm; not full64")
    fig.savefig(HERE / "performance.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for row_axes, workload in zip(axes, ("historical", "independent")):
        for ax, factor in zip(row_axes, ("shared/separate", "metadata/plain", "global/independent")):
            data = [r for r in comparisons if r["workload"] == workload and r["factor"] == factor]
            for control in sorted({r["control"] for r in data}):
                line = sorted((r for r in data if r["control"] == control), key=lambda r: r["batch"])
                ax.plot([r["batch"] for r in line], [r["ratio"] for r in line], "o-", label=control)
            ax.axhline(1, color="black", lw=1)
            ax.set(title=workload + ": " + factor, xlabel="Batch size", ylabel="Paired speed ratio")
            ax.set_xscale("log", base=2)
            ax.set_xticks((1, 8, 64), ("1", "8", "64"))
            ax.grid(alpha=.2)
            if data:
                ax.legend(fontsize=7)
    fig.suptitle("Matched factors; shared coda changes draft context; no confidence intervals")
    fig.savefig(HERE / "factor-effects.png", dpi=145)
    plt.close(fig)
    import markdown
    body = markdown.markdown((HERE / "README.md").read_text(), extensions=["tables"])
    findings = HERE / "findings.md"
    if findings.exists():
        body += markdown.markdown(findings.read_text(), extensions=["tables"])
    (HERE / "report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Huginn归因对照</title>'
        '<style>body{font:16px/1.7 system-ui;max-width:1250px;margin:40px auto;padding:0 20px}'
        'img{max-width:100%}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #ddd}</style>'
        + body + '<p>已收取' + str(audit["completed_groups"]) + '/6开发组，'
        + str(len(rows)) + '个计时臂。完整性见审计。</p><img src="performance.png">'
        '<img src="factor-effects.png"><p><a href="audit.json">审计</a> · '
        '<a href="metrics.csv">全部速度</a> · <a href="factor-effects.csv">匹配因子对照</a></p></html>')
    print(json.dumps({k: v for k, v in audit.items() if k not in ("quiet_work_checks", "allocation_work_checks")}))


if __name__ == "__main__":
    main()
