"""Recompute completed-slot witnesses from frozen input bytes; no GPU execution."""
from copy import deepcopy
import csv
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from bench.common import ROOT, digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import CONFIG, sha256_file

HERE = Path(__file__).resolve().parent
SOURCE = "88d3015e9bb858174444a5c767659dae48c266ec"
FROZEN_SHA = "1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc"
FROZEN = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"
ARCHIVE = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
GPU = "GPU-58be08bf-a633-ff91-026d-3b66305e451e"
BASELINES = ("wavefront", "loopspec", "loopspec_dual", "copyloop", "loopcache1",
             "loopcache2", "loopcache3", "loopfill", "packloop")
METHODS = (*BASELINES, "forest_full", "forest")


@cache
def source_hash(path):
    return sha256(subprocess.check_output(["git", "-C", str(ROOT),
                                          "show", SOURCE + ":" + path])).hexdigest()


def main():
    assert sha256_file(FROZEN) == FROZEN_SHA
    launch = read_json(HERE / "launch.json")
    assert launch["code_commit"] == SOURCE and launch["gpu_uuid"] == GPU
    assert launch["methods"] == list(METHODS)
    assert launch["planned_groups"] == 64 and launch["planned_timed_arms"] == 768
    assert launch["protected_min_active"] == 64 and not launch["new_calibration"]
    assert launch["candidate_plan_sha256"] == sha256_file(HERE / "candidate-plan.json.gz")
    queue_path = HERE / "resume-queue.json"
    resume_sources_verified = False
    if queue_path.exists():
        queue = read_json(queue_path)
        assert queue["gpu_execution_source_commit"] == SOURCE and queue["gpu_source_unchanged"]
        for deployed, original in (("driver_verified_resume.py", "driver.py"),
                                   ("resume_after.py", "resume_after.py")):
            path = str((HERE / original).relative_to(ROOT))
            raw = subprocess.check_output(["git", "-C", str(ROOT), "show",
                queue["verification_source_commit"] + ":" + path])
            assert sha256(raw).hexdigest() == queue["files"][deployed]
        resume_sources_verified = True
    plan = read_json(HERE / "candidate-plan.json.gz")
    assert plan["mixed64_plan_sha256"] == FROZEN_SHA and plan["matrix_sha256"] == sha256_file(CONFIG)
    expected_sources = set(subprocess.check_output(["git", "-C", str(ROOT),
        "ls-tree", "-r", "--name-only", SOURCE, "bench/recurrent"], text=True).splitlines())
    expected_sources = {p for p in expected_sources
                        if Path(p).parent.as_posix() == "bench/recurrent" and p.endswith(".py")}
    matrix, rows, checked, bindings, completed_cells = read_json(CONFIG), [], [], [], []
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        assets = Path(temporary)
        with tarfile.open(ARCHIVE) as tar:
            manifest = json.load(tar.extractfile("manifest.json"))
            for checksum, destination in (
                (matrix["canonical"]["sha256"], assets / matrix["canonical"]["path"]),
                (matrix["independent_cohort_sha256"], assets / "cohort.json"),
            ):
                item, = [f for f in manifest["files"] if f["sha256"] == checksum]
                raw = tar.extractfile(item["path"]).read()
                assert sha256(raw).hexdigest() == checksum
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)
        for job in launch["jobs"]:
            batch, key = job["batch"], job["key"]
            records, cases = paired64.load_cases(matrix, assets, assets / "cohort.json",
                "huginn-3.5b", "independent", batch)
            slots = paired64.frozen_slots((FROZEN, FROZEN_SHA), matrix,
                "huginn-3.5b", "independent", batch, records, cases)
            assert len(slots) == job["groups"]
            binding_path = HERE / (key + "-binding.json")
            if not binding_path.exists():
                continue
            binding = unseal(binding_path)
            assert binding["code_commit"] == SOURCE and binding["gpu_uuid"] == GPU
            assert binding["original_frozen_sha256"] == FROZEN_SHA
            assert binding["plan_sha256"] == launch["candidate_plan_sha256"]
            assert binding["runner_sha256"] == launch["runner_sha256"] == source_hash("scripts/run_forest_mixed64.py")
            assert set(binding["sources"]) == expected_sources
            assert all(source_hash(path) == value for path, value in binding["sources"].items())
            assert binding["canonical_free_slots"] and binding["original_inputs_unchanged"]
            assert binding["memory_configuration"]["requested_mem_fraction_static"] == .94
            original, = [c for c in plan["cells"] if
                (c["model"], c["draft"], c["workload"], c["batch"]) ==
                ("huginn-3.5b", 8, "independent", batch)]
            cell = binding["cell"]
            assert digest(cell) == job["cell_sha256"]
            assert cell["execution_derivation"]["original_cell_sha256"] == digest(original)
            for name in ("ar", *BASELINES):
                assert cell["arms"][name] == original["arms"][name]
            for name in original.keys() - {"arms"}:
                assert cell[name] == original[name]
            assert cell["samples"] == [list(s) for s in slots]
            full = deepcopy(original["arms"]["forest"])
            full["alias"] = "same_residency_full"
            full["config"]["allocation"] = "independent"
            assert cell["arms"]["forest_full"] == full
            candidate = deepcopy(full)
            candidate.update(alias="protected_direct_active64", implementation="forest_stage_budget",
                stage_budget=dict(rows_per_request=3, allocation="independent", priority="protected",
                                  min_active=64, selection_backend="direct"))
            assert cell["arms"]["forest"] == candidate
            bindings.append(key)
            packet_path = HERE / (key + ".json.gz")
            packet = unseal(packet_path) if packet_path.exists() else None
            if packet is not None:
                assert all(digest(packet[k]) == digest(value) for k, value in binding.items())
                recomputed = paired64.summarize(packet["cases"], slots, records, 128, METHODS,
                    share_prompt_kv=False, require_witnesses=True)
                assert digest(recomputed) == digest(packet["summary"])
                terminal = read_json(HERE / (key + "-terminal.json"))
                assert terminal["result_sha256"] == sha256_file(packet_path)
                assert terminal["log_sha256"] == sha256_file(HERE / (key + ".log"))
                assert terminal["complete"]
                assert terminal["returncode"] == terminal["raw_terminal"]["returncode"]
                assert terminal["groups"] == len(slots)
                assert not packet["interrupted_attempts"]
                matched = all(m["matched_cases"] == len(slots)
                              for m in recomputed["methods"].values())
                assert packet["status"] == ("ok" if matched else "mismatch")
                assert terminal["accepted"] == (matched and terminal["returncode"] == 0)
                if terminal["accepted"]:
                    completed_cells.append(key)
            for path in sorted(HERE.glob(key + "-slot-*.json.gz")):
                index = int(path.name.split("-slot-")[1].split(".")[0])
                saved = unseal(path)
                assert saved["binding_sha256"] == digest(binding)
                row = saved["row"]
                if packet is not None:
                    assert digest(row) == digest(packet["cases"][index])
                valid = paired64.verify_slot(row, slots[index], records, 128, index, METHODS,
                    share_prompt_kv=False, require_witnesses=True)
                arms = row["arms"]
                enabled = arms["forest"]["forest"]["stage_budget"]["counters"]["enabled_steps"]
                assert bool(enabled) == (batch == 64)
                if batch < 64:
                    for field in ("recurrent_forwards", "loop_rows", "loop_steps", "physical_readout"):
                        assert arms["forest"][field] == arms["forest_full"][field]
                    for field in ("work", "generation", "suffix"):
                        assert arms["forest"]["forest"][field] == arms["forest_full"]["forest"][field]
                matched = all(valid.values())
                checked.append(dict(batch=batch, slot=index, matched=matched, sha256=sha256_file(path)))
                for method, arm in arms.items():
                    assert arm["batch_seconds"] > 0
                    rows.append(dict(batch=batch, slot=index, method=method, output_tokens=arm["output_tokens"],
                        seconds=arm["batch_seconds"], tokens_per_second=arm["output_tokens"] / arm["batch_seconds"],
                        core_forwards=arm["recurrent_forwards"], actual_loop_rows=arm["loop_rows"],
                        coda_rows=arm["physical_readout"]["coda_rows"],
                        loop_steps=arm["loop_steps"],
                        decoded_tokens=arm["decoded_tokens"],
                        execution_selection_seconds=arm.get("forest", {}).get(
                            "stage_budget", {}).get("selection_seconds", 0),
                        matched_to_ar=(method == "ar" or valid[method]),
                        group_all_matched=matched))
    counts = {b: sum(c["batch"] == b for c in checked) for b in (1, 2, 4, 8, 16, 32, 64)}
    matrix_path = HERE / "terminal-matrix.json"
    matrix_receipt = read_json(matrix_path) if matrix_path.exists() else None
    terminal_verified = False
    failures = []
    for job in launch["jobs"]:
        path = HERE / (job["key"] + "-terminal.json")
        if path.exists():
            terminal = read_json(path)
            if not terminal["accepted"]:
                failures.append(dict(key=job["key"], returncode=terminal["returncode"],
                    complete=terminal["complete"], failure=terminal["failure"],
                    raw_terminal=terminal.get("raw_terminal")))
    if matrix_receipt is not None and matrix_receipt["stage"] == "complete":
        assert matrix_receipt["completed_groups"] == 64
        assert {r["key"] for r in matrix_receipt["terminal"]} == {j["key"] for j in launch["jobs"]}
        for item in matrix_receipt["terminal"]:
            assert item == read_json(HERE / (item["key"] + "-terminal.json"))
        terminal_verified = True
    audit = dict(source=SOURCE, original_frozen_sha256=FROZEN_SHA, gpu_uuid=GPU,
        verified_bindings=bindings, verified_completed_groups=len(checked), planned_groups=64,
        counts_by_batch=counts, matched_groups=sum(c["matched"] for c in checked),
        all_recorded_slots_match=all(c["matched"] for c in checked) if checked else None,
        binding_verification_scope="available_bindings_only",
        witness_verification_scope="completed_slots_only",
        original_baseline_and_input_hashes_verified=True if bindings else None,
        shared_ar_witnesses_recomputed=bool(checked),
        resume_controller_sources_verified=resume_sources_verified,
        verified_completed_cells=completed_cells,
        terminal_controller_verified=terminal_verified,
        observed_terminal_failures=failures,
        panel_complete=len(checked) == 64 and all(c["matched"] for c in checked)
            and len(completed_cells) == 7 and terminal_verified,
        goal_complete=False, checked_slots=checked)
    (HERE / "partial-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if rows:
        with (HERE / "partial-metrics.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
