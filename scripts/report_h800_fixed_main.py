"""Audit published fixed-main groups, including carried timing provenance."""
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from functools import cache
from hashlib import sha256
import html
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from bench.common import ROOT, decode_json_bytes, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.forest_evaluation import validate_arm
from bench.recurrent.forest_costs import bind_costs
from bench.recurrent.fixed_main_evaluation import classify
from bench.recurrent.fixed_main_protocol import ORCHESTRATION, verify_measurement_protocol
from scripts.a800_failure import memory_failure
from bench.recurrent.matrix import CONFIG
from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA
from scripts.publish_forest_groups import validate_archive
from scripts.report_huginn_h800_fixed64 import audit as audit_previous
from scripts.report_huginn_h800_fixed64 import INPUT_ARCHIVE, FROZEN, QUOTAS
from scripts.run_h800_fixed_main import PANELS, baseline_cell

DIRECTORY = ROOT / "docs/research/global_speculation_forest/experiments/20261206-h800-fixed-main"


def contents(path, receipt):
    if Path(receipt["archive"]).name != receipt["archive"]:
        raise ValueError("Archive filename is not a basename")
    raw = path.read_bytes()
    validate_archive(raw, receipt)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        return {member.name: archive.extractfile(member).read() for member in archive.getmembers()}


def sealed(name, raw):
    packet = decode_json_bytes(name, raw)
    if packet.pop("payload_sha256", None) != _payload_digest(packet):
        raise ValueError("Invalid checkpoint payload")
    return packet


@cache
def source_hash(commit, path):
    return sha256(subprocess.check_output(["git", "-C", str(ROOT), "show",
                                           commit + ":" + path])).hexdigest()


@cache
def original_plan():
    previous = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-h800-fixed64/group-archives"
    receipt_path = next(iter(sorted(previous.glob("*slot-00.json"))))
    receipt = read_json(receipt_path)
    files = contents(previous / receipt["archive"], receipt)
    launch = json.loads(files["launch.json"])
    path = next(name for name in files if name.endswith("/results/candidate-plan.json.gz"))
    if sha256(files[path]).hexdigest() != launch["candidate_plan_sha256"]:
        raise ValueError("Original candidate plan bytes differ")
    return decode_json_bytes(path, files[path])


def work_counters(timings, target_depth):
    """Describe observed executor work; counters are not a GPU time profile."""
    def total(field):
        return sum(t[field] for t in timings) if timings and all(
            isinstance(t.get(field), (int, float)) for t in timings) else None
    decoded, steps, rows = (total(field) for field in ("decoded_tokens", "loop_steps", "loop_rows"))
    readouts = {}
    for field in ("coda_rows", "vocabulary_rows", "requested_rows"):
        values = [t.get("physical_readout", {}).get(field) for t in timings]
        readouts[field] = sum(values) if values and all(
            isinstance(v, (int, float)) for v in values) else None
    return dict(decoded_tokens=decoded, loop_steps=steps, loop_rows=rows,
        gamma=target_depth * decoded / steps if target_depth and decoded and steps else None,
        loop_rows_per_decoded_token=rows / decoded if decoded and rows is not None else None,
        readout_rows=readouts,
        readout_rows_per_decoded_token={
            k: v / decoded if decoded and v is not None else None for k, v in readouts.items()})


def aggregate(rows, methods, expected, *, blocked=None, target_depth=None):
    """Rates use identical paired groups; partial results never become full tiers."""
    blocked = blocked or {}
    result = {}
    for method in ("ar", *methods):
        selected = [r for r in rows if method in r["arms"]]
        failed = [dict(slot=r["slot"], **r["arm_failures"][method]) for r in rows
                  if method in r.get("arm_failures", {})]
        matched = sum(method == "ar" or all(x is None for x in
                      r["first_shared_ar_difference"][method]) for r in selected)
        rate = sum(r["arms"][method]["output_tokens"] for r in selected) / sum(
            r["arms"][method]["batch_seconds"] for r in selected) if selected else None
        ar_rate = sum(r["arms"]["ar"]["output_tokens"] for r in selected) / sum(
            r["arms"]["ar"]["batch_seconds"] for r in selected) if selected else None
        complete = (expected > 0 and len(selected) == expected and matched == expected
                    and rate is not None and ar_rate is not None
                    and not failed and method not in blocked)
        observations = []
        missing = []
        for row in selected:
            # A ratio depends on both arms. Preserve witnesses for each rather
            # than silently dropping a contaminated pair from the frozen plan.
            for arm in dict.fromkeys(("ar", method)):
                timing = row["arms"][arm]
                fields = ("foreign_gpu_pids_before", "foreign_gpu_pids_after")
                if not all(field in timing for field in fields):
                    missing.append(dict(slot=row["slot"], arm=arm))
                elif any(timing[field] for field in fields):
                    observations.append(dict(slot=row["slot"], arm=arm,
                        before=timing[fields[0]], after=timing[fields[1]]))
        result[method] = dict(completed_groups=len(selected), matched_groups=matched,
            failed_groups=len(failed), expected_groups=expected, failures=failed,
            observed_external_gpu_processes=observations,
            missing_gpu_process_observations=missing,
            contention_risk=bool(observations),
            observed_work=work_counters([r["arms"][method] for r in selected], target_depth),
            capacity_precheck=blocked.get(method), tokens_per_second=rate,
            paired_ar_tokens_per_second=ar_rate,
            provisional_speedup=rate / ar_rate if rate is not None and matched == len(selected) else None,
            speedup=rate / ar_rate if complete else None, tier_complete=complete)
    return result


def measurement_outcomes(cell):
    """Account for execution separately from successful, matching speedup tiers."""
    expected = cell["expected_groups"]
    methods = cell["methods"]
    counts = dict(successful=0, token_drift=0, classified_failure=0,
                  capacity_precheck=0, missing=0)
    accounted = expected > 0 and bool(methods)
    for stats in methods.values():
        done, failed = stats["completed_groups"], stats["failed_groups"]
        matched = stats["matched_groups"]
        blocked = stats["capacity_precheck"] is not None
        prechecked = expected if blocked and done == failed == 0 else 0
        counts["successful"] += matched
        counts["token_drift"] += done - matched
        counts["classified_failure"] += failed
        counts["capacity_precheck"] += prechecked
        counts["missing"] += max(0, expected - done - failed - prechecked)
        accounted = accounted and (
            stats["expected_groups"] == expected and 0 <= matched <= done
            and done >= 0 and failed >= 0 and done + failed + prechecked == expected
            and (not blocked or done == failed == 0))
    final = cell.get("terminal_status")
    receipt = cell.get("terminal_receipt", {})
    exitcode = 1 if final == "mismatch" else 0
    complete = bool(accounted and cell["groups"] == expected
        and cell["terminal_published"]
        and final in ("ok", "complete_with_failures", "mismatch")
        and receipt.get("returncode") == exitcode
        and receipt.get("groups") == expected)
    if complete:
        status = ("complete_with_token_drift" if counts["token_drift"] else
                  "complete_with_declared_failures" if
                  counts["classified_failure"] or counts["capacity_precheck"] else "complete")
    else:
        status = ("stopped_incomplete" if cell["terminal_published"] else
                  "awaiting_terminal_receipt" if accounted else "pending")
    return dict(status=status, measurements_complete=complete,
                all_planned_arm_outcomes_recorded=bool(accounted), arm_groups=counts)


def verify_capacity_precheck(packet, job, records, slots):
    """Recompute the current full-reservation policy, not an algorithmic bound."""
    blocked = packet["blocked_methods"]
    if not blocked:
        return
    if (set(blocked) != {"loopspec_dual"} or job["model"] != "huginn-3.5b"
            or job["draft"] != 2):
        raise ValueError("Unexpected preflight exclusion")
    failure = blocked["loopspec_dual"]
    full = baseline_cell(packet["cost_cell"], job["draft"], records, slots, 128)
    if (failure["kind"] != "capacity_precheck" or failure["signal"] != "KV_CAPACITY_PRECHECK"
            or failure["memory_fraction_static"] != .94
            or failure["physical_gpu_bytes"] <= 0
            or failure["theoretical_rows_per_request"] != 2583
            or failure["full_arena_kv_bytes"] != full["arena"]["kv_bytes"]
            or full["arena"]["kv_bytes"] <= failure["physical_gpu_bytes"] * .94):
        raise ValueError("Capacity preflight differs from full arena recomputation")


def audit_new(directory):
    current = directory / "recovery-v3"
    archives = current / "group-archives"
    carry_receipt = read_json(current / "carried-bindings-receipt.json")
    carry_files = contents(current / carry_receipt["archive"], carry_receipt)
    carried = {}
    for item in carry_receipt["bindings"]:
        key = item["key"]
        raw = carry_files[key + "/binding.json"]
        original = sealed("binding.json", raw)
        if sha256(raw).hexdigest() != item["sha256"] or digest(original) != item["binding_sha256"]:
            raise ValueError("Carried binding receipt differs")
        carried[key] = original
    receipts = [read_json(path) for path in sorted(archives.glob("*.json"))]
    launches, inputs, groups, terminals = {}, {}, {}, {}
    for receipt in receipts:
        identity = receipt["identity"]
        if identity["run"] != "h800-fixed-main-20261206-v3":
            raise ValueError("Unexpected study identity")
        files = contents(archives / receipt["archive"], receipt)
        launch_raw = files["launch.json"]
        launches[sha256(launch_raw).hexdigest()] = json.loads(launch_raw)
        key, slot = identity["key"], identity["slot"]
        if slot == "inputs":
            path = "inputs/" + key + ".json.gz"
            inputs[key] = (sha256(files[path]).hexdigest(), decode_json_bytes(path, files[path]))
        elif slot.startswith("slot-"):
            if (key, slot) in groups:
                raise ValueError("Duplicate published timing group")
            groups[key, slot] = (receipt, files)
        elif slot == "terminal":
            terminals[key] = (receipt, files)
    if len(launches) != 1:
        raise ValueError("Expected one immutable current launch")
    launch = next(iter(launches.values()))
    if (launch["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
            or sha256(FROZEN.read_bytes()).hexdigest() != ORIGINAL_FROZEN_SHA
            or launch["tokens"] != 128 or launch["timed_executions_per_arm_group"] != 1
            or launch["new_calibration"] or tuple(map(tuple, launch["panels"])) != PANELS):
        raise ValueError("Launch differs from requested fixed64 scope")
    jobs = {j["key"]: j for j in launch["jobs"]}
    if len(jobs) != 49 or sum(j["groups"] for j in jobs.values()) != 448:
        raise ValueError("Requested seven new panels are incomplete in the launch")
    matrix = read_json(CONFIG)
    rows_by_key = defaultdict(list)
    checked, bindings, checked_costs = [], {}, set()
    original_cells = {(c["model"], c["draft"], c["workload"], c["batch"]): c
                      for c in original_plan()["cells"]}
    with tempfile.TemporaryDirectory() as temporary:
        assets = Path(temporary)
        with tarfile.open(INPUT_ARCHIVE) as archive:
            manifest = json.load(archive.extractfile("manifest.json"))
            for checksum, path in ((matrix["canonical"]["sha256"], assets / matrix["canonical"]["path"]),
                                   (matrix["independent_cohort_sha256"], assets / "cohort.json")):
                item = next(m for m in manifest["files"] if m["sha256"] == checksum)
                raw = archive.extractfile(item["path"]).read()
                if sha256(raw).hexdigest() != checksum:
                    raise ValueError("Original input closure changed")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        expected = {}
        for key, (input_sha, packet) in inputs.items():
            job = jobs[key]
            if input_sha != job["input_sha256"]:
                raise ValueError("Prepared input archive differs from launch")
            cost_cell = packet["cost_cell"]
            original = original_cells[cost_cell["model"], cost_cell["draft"],
                                      cost_cell["workload"], cost_cell["batch"]]
            if digest(original) != digest(cost_cell):
                raise ValueError("Cost/configuration source differs from original frozen cell")
            records, cases = paired64.load_cases(matrix, assets,
                assets / "cohort.json" if job["workload"] == "independent" else None,
                job["model"], job["workload"], job["batch"])
            slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), matrix, job["model"],
                                         job["workload"], job["batch"], records, cases)
            if digest(slots) != digest(packet["slots"]) or len(slots) != job["groups"]:
                raise ValueError("Prepared slots differ from original frozen plan")
            for case in slots:
                for token_key in case:
                    if tuple(packet["records"][token_key][0]) != records[token_key][0]:
                        raise ValueError("Prepared token input differs")
            verify_capacity_precheck(packet, job, records, slots)
            cell = baseline_cell(packet["cost_cell"], job["draft"], records, slots, 128,
                                 excluded=tuple(packet["blocked_methods"]))
            if digest(cell) != job["cell_sha256"] or digest(cell) != digest(packet["cell"]):
                raise ValueError("Actual baseline configuration differs from prepared derivation")
            expected[key] = records, slots, packet
        for (key, slot_name), (receipt, files) in sorted(groups.items()):
            if key not in expected:
                raise ValueError("A timing group was published before its exact input archive")
            records, slots, packet = expected[key]
            job = jobs[key]
            slot = int(slot_name.removeprefix("slot-"))
            prefix = "cells/" + key + "/"
            binding = sealed("binding.json", files[prefix + "binding.json"])
            if (binding["code_commit"] != launch["code_commit"]
                    or binding["input_sha256"] != job["input_sha256"]
                    or digest(binding["cell"]) != job["cell_sha256"]
                    or binding["original_frozen_sha256"] != ORIGINAL_FROZEN_SHA):
                raise ValueError("Timing binding differs")
            if key in bindings and digest(bindings[key]) != digest(binding):
                raise ValueError("One cell changed source/device/parameters between groups")
            bindings[key] = binding
            for path, checksum in binding["sources"].items():
                if source_hash(binding["code_commit"], path) != checksum:
                    raise ValueError("Measured code file differs from committed source")
            if key not in checked_costs:
                _, transfer = bind_costs(packet["values"], binding["packloop_costs"]["actual_identity"],
                    packet["cost_cell"], records, 128, matrix, plan_sha=ORIGINAL_FROZEN_SHA,
                    allow_h800_transfer=True)
                if digest(dict(packet["provenance"], **transfer)) != digest(binding["packloop_costs"]):
                    raise ValueError("PackLoop scheduling-input transfer differs")
                checked_costs.add(key)
            original = carried.get(key)
            if "carried_binding_sha256" in binding:
                if original is None or digest(original) != binding["carried_binding_sha256"]:
                    raise ValueError("Carried measurement lacks its original binding evidence")
                for field in ("cell", "tokens", "context", "seed", "gpu_uuid", "input_sha256",
                              "original_frozen_sha256", "memory_fraction_static",
                              "runtime", "packloop_costs", "d2_cost_transfer"):
                    if digest(original[field]) != digest(binding[field]):
                        raise ValueError("Carried measurement changes " + field)
                for path, checksum in original["sources"].items():
                    if source_hash(original["code_commit"], path) != checksum:
                        raise ValueError("Carried source file differs")
                    if (path.startswith("bench/recurrent/") and path != ORCHESTRATION
                            and binding["sources"].get(path) != checksum):
                        raise ValueError("Carried computation source changed")
                verify_measurement_protocol(original, binding)
            complete = sealed("complete.json.gz", files[prefix + slot_name + "/complete.json.gz"])
            if complete["binding_sha256"] != digest(binding):
                raise ValueError("Group binding checksum differs")
            row = complete["row"]
            available = [name for name in BASELINES if name in row["arms"]]
            attempted = [name for name in BASELINES if name not in packet["blocked_methods"]]
            if (set(available) | set(row["arm_failures"])) != set(attempted):
                raise ValueError("Group omitted an unclassified method")
            if row["attempted_order"] != paired64.arm_order(slot, attempted):
                raise ValueError("Attempted execution order differs")
            valid = paired64.verify_slot(row, slots[slot], records, 128, slot, available,
                share_prompt_kv=packet["cell"]["share_prompt_kv"], require_witnesses=True)
            for name in ("ar", *available):
                saved = sealed(name + ".json.gz", files[prefix + slot_name + "/" + name + ".json.gz"])
                expected_key = dict(binding_sha256=digest(binding), slot=slot, arm=name,
                    request_ids=[paired64.request_id(slot, k, i) for i, k in enumerate(slots[slot])],
                    input_sha256=[digest(records[k][0]) for k in slots[slot]], tokens=128)
                if saved["key"] != expected_key or digest(saved["timing"]) != digest(row["arms"][name]):
                    raise ValueError("Raw timing differs from group or request identity")
                validate_arm(saved, slots[slot], records, 128, slot, packet["cell"]["share_prompt_kv"])
                origin = saved["measurement_origin"]
                if not origin["newly_timed"]:
                    path = prefix + slot_name + "/origin-" + name + ".json.gz"
                    old_raw = files[path]
                    old = sealed(name + ".json.gz", old_raw)
                    if (original is None or origin["source"] != original["code_commit"]
                            or sha256(old_raw).hexdigest() != origin["sha256"]
                            or old["key"] != dict(expected_key, binding_sha256=digest(original))
                            or digest((old["timing"], old["sequences"])) != digest((saved["timing"], saved["sequences"]))):
                        raise ValueError("Carried successful arm was modified or rebound")
                elif origin["source"] != binding["code_commit"]:
                    raise ValueError("Newly measured arm has a different source")
            for name, failure in row["arm_failures"].items():
                saved = sealed(name + ".failure.json", files[prefix + slot_name + "/" + name + ".failure.json"])
                if saved["failure"] != failure:
                    raise ValueError("Raw failure classification differs")
                expected_key = dict(binding_sha256=digest(binding), slot=slot, arm=name,
                    request_ids=[paired64.request_id(slot, k, i) for i, k in enumerate(slots[slot])],
                    input_sha256=[digest(records[k][0]) for k in slots[slot]], tokens=128)
                if saved["key"] != expected_key:
                    raise ValueError("Failed arm belongs to a different request or device")
                if failure["kind"] not in ("native_frontier_capacity_rejected", "cuda_oom", "kv_capacity_rejected"):
                    raise ValueError("Unrecognized failure")
                observed = memory_failure(failure["exception"])
                if failure["exception"] == "RuntimeError: no room for mandatory CopyLoop draft row":
                    observed = classify(RuntimeError("no room for mandatory CopyLoop draft row"))
                if observed is None or observed["kind"] != failure["kind"]:
                    raise ValueError("Failure kind has no matching original signal")
                if failure.get("newly_attempted") is False:
                    attempt_name = failure.get("origin_attempt", name + ".attempt-000.json")
                    if Path(attempt_name).name != attempt_name:
                        raise ValueError("Unsafe original attempt name")
                    path = prefix + slot_name + "/origin-" + attempt_name
                    old_attempt = sealed(Path(path).name, files[path])
                    if (original is None or old_attempt["status"] != "failed"
                            or old_attempt["key"] != dict(expected_key, binding_sha256=digest(original))
                            or old_attempt["exception"] != failure["exception"]):
                        raise ValueError("Carried failure has no matching original attempt")
                    if failure.get("origin_attempt_sha256") and (
                            sha256(files[path]).hexdigest() != failure["origin_attempt_sha256"]):
                        raise ValueError("Carried failure bytes changed")
            rows_by_key[key].append(row)
            checked.append(dict(key=key, slot=slot, archive_sha256=receipt["sha256"],
                successful_methods=available, all_successful_outputs_match_AR=all(valid.values()),
                failures=row["arm_failures"], gpu_uuid=binding["gpu_uuid"]))
    cells = []
    for job in launch["jobs"]:
        key = job["key"]
        packet = inputs[key][1] if key in inputs else None
        rows = sorted(rows_by_key[key], key=lambda r: r["slot"])
        blocked = packet["blocked_methods"] if packet else {}
        borrowing = packet["values"].get("ragged_source_cell") if packet else None
        caveats = ["调度成本沿用 A800→H800"]
        if job["model"] == "huginn-3.5b" and job["draft"] == 2:
            caveats.append("调度成本沿用 D4→D2")
        if borrowing:
            caveats.append(f"注意力成本借用 B{borrowing['batch']}→B{job['batch']}；宽度文件保留请求档位")
        cells.append(dict(key=key, model=job["model"], draft=job["draft"], workload=job["workload"],
            batch=job["batch"], expected_groups=job["groups"], groups=len(rows),
            preparation_stage=job["stage"], input_failure=job.get("failure"),
            terminal_published=key in terminals,
            scheduling_caveats=caveats,
            methods=aggregate(rows, BASELINES, job["groups"], blocked=blocked,
                              target_depth=packet["cell"]["target_depth"] if packet else None)))
        cells[-1]["contention_risk"] = any(v["contention_risk"] for v in cells[-1]["methods"].values())
        if key in terminals:
            _, files = terminals[key]
            terminal = json.loads(files["terminals/" + key + ".json"])
            cells[-1]["terminal_receipt"] = terminal
            progress_path = "cells/" + key + ".progress.json"
            if progress_path in files:
                cells[-1]["last_phase"] = json.loads(files[progress_path]).get("stage")
            path = "cells/" + key + "/result.json.gz"
            if path in files:
                final = sealed("result.json.gz", files[path])
                if digest(final["cases"]) != digest(rows) or len(rows) != job["groups"]:
                    raise ValueError("Terminal result differs from independently published groups")
                for name, stats in final["summary"]["methods"].items():
                    verified = cells[-1]["methods"][name]
                    if (stats["completed_cases"], stats["requested_cases"], stats["matched_cases"]) != (
                            verified["completed_groups"], job["groups"], verified["matched_groups"]):
                        raise ValueError("Terminal summary counts differ")
                    observed = stats["timing"]["tokens_per_second"] if stats["timing"] else None
                    if observed != verified["tokens_per_second"]:
                        raise ValueError("Terminal summary throughput differs")
                cells[-1]["terminal_status"] = final["status"]
            else:
                cells[-1]["terminal_status"] = "failed_before_full_result"
        cells[-1]["execution_coverage"] = measurement_outcomes(cells[-1])
    all_groups = all(c["expected_groups"] > 0 and c["groups"] == c["expected_groups"]
                     and c["terminal_published"] for c in cells)
    all_methods = all_groups and all(c.get("terminal_status") == "ok" and
        all(v["tier_complete"] for v in c["methods"].values()) for c in cells)
    measurements_complete = all(c["execution_coverage"]["measurements_complete"] for c in cells)
    return dict(kind="published-h800-fixed-main-audit-v1", observed_at=datetime.now(timezone.utc).isoformat(),
        source=launch["code_commit"], frozen_plan_sha256=ORIGINAL_FROZEN_SHA,
        requested_new_groups=448, verified_published_new_groups=len(checked),
        all_published_successful_outputs_match_AR=all(r["all_successful_outputs_match_AR"] for r in checked),
        checked=checked, cells=cells, all_groups_published=all_groups,
        all_scheduled_measurements_complete=measurements_complete,
        completed_measurement_tiers=sum(
            c["execution_coverage"]["measurements_complete"] for c in cells),
        all_method_tiers_complete=all_methods, whole_study_complete=all_methods, goal_complete=False)


def reused_cells(old_audit, old_metrics):
    grouped = defaultdict(list)
    for row in old_metrics:
        grouped[row["batch"], row["method"]].append(row)
    cells = []
    for batch in sorted(QUOTAS):
        methods = {}
        ar = {r["slot"]: r for r in grouped[batch, "ar"]}
        if len(ar) != len(grouped[batch, "ar"]):
            raise ValueError("Duplicate reused AR slot")
        for name in ("ar", *BASELINES, "forest_full", "forest"):
            rows = grouped[batch, name]
            if len({r["slot"] for r in rows}) != len(rows):
                raise ValueError("Duplicate reused method slot")
            paired = [r for r in rows if r["slot"] in ar]
            matched = sum(bool(r["matched_to_ar"]) for r in paired)
            rate = sum(r["output_tokens"] for r in paired) / sum(r["seconds"] for r in paired) if paired else None
            ar_rate = sum(ar[r["slot"]]["output_tokens"] for r in paired) / sum(
                ar[r["slot"]]["seconds"] for r in paired) if paired else None
            complete = (old_audit["panel_complete"] and len(paired) == QUOTAS[batch]
                        and matched == QUOTAS[batch])
            ratio = rate/ar_rate if paired and matched == len(paired) else None
            methods[name] = dict(completed_groups=len(paired), matched_groups=matched,
                failed_groups=0, expected_groups=QUOTAS[batch], failures=[], capacity_precheck=None,
                contention_risk=any(r.get("potential_external_gpu_contention", False) for r in paired),
                tokens_per_second=rate, paired_ar_tokens_per_second=ar_rate,
                provisional_speedup=ratio, speedup=ratio if complete else None, tier_complete=complete)
        cells.append(dict(key=f"reused-d8-independent-b{batch}", model="huginn-3.5b", draft=8,
            workload="independent", batch=batch, expected_groups=QUOTAS[batch], groups=len(ar),
            terminal_published=old_audit["panel_complete"], methods=methods,
            execution_coverage=dict(measurements_complete=bool(
                old_audit["panel_complete"] and len(ar) == QUOTAS[batch] > 0
                and all(v["tier_complete"] for v in methods.values()))),
            scheduling_caveats=["调度成本沿用 A800→H800"], contention_risk=batch in (2, 8)))
    return cells


def render(report, old_audit, old_metrics):
    cells = deepcopy(report["cells"]) + reused_cells(old_audit, old_metrics)
    data = json.dumps(dict(cells=cells), ensure_ascii=False).replace("</", "<\\/")
    total = report["verified_published_new_groups"] + old_audit["groups"]
    page = r'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>H800 固定批主实验</title>
<style>body{font:15px system-ui;margin:32px auto;max-width:1480px;padding:0 24px;color:#152536;background:#f8fafc}
h1{font-size:28px}.box{background:white;border:1px solid #dce3eb;border-radius:12px;padding:18px;margin:16px 0}
.note{background:#fff3d8}label{display:inline-block;margin:6px 18px 6px 0}select{padding:6px}svg{width:100%;height:370px}
.plots{display:grid;grid-template-columns:1fr 1fr;gap:16px}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{text-align:left;padding:7px;border-bottom:1px solid #e5e9f0}th{position:sticky;top:0;background:#edf2f8}
.scroll{max-height:680px;overflow:auto}.muted{color:#64748b}button{padding:6px 12px;margin:4px}
@media(max-width:850px){.plots{grid-template-columns:1fr}}</style>
<h1>H800 固定批主实验</h1><p>@@TOTAL@@ / 512 组原始证据已核验，其中新增补测 @@NEW@@ / 448，已完成的深度 8 独立面板复用 64 组。</p>
<p>新增补测中 @@TIERS@@ / 49 档测速执行已核验完成，包含保留明确失败结果的档位；这不表示所有方法成功。</p>
<p class="muted">快照时间 @@TIME@@。每面板跨 B=1/2/4/8/16/32/64 合计 64 次批推理；128 输出 token，每臂每组计时一次。同卡全深度 SGLang AR。</p>
<div class="box note">进行中的档位默认不画正式加速点。勾选临时结果后可查看已有组的吞吐；临时倍率仅使用同一组的 AR。
容量预检、原生前沿容量拒绝、CUDA OOM 分别记录，失败不填 0×。
PackLoop 调度成本沿用 A800→H800；深度 2 另沿用 D4→D2，实际推理深度为 2。
部分 B32 点因原成本字节缺失借用 B64 活跃请求数表，宽度文件仍取 B32；逐点备注列明实际迁移。这些调度输入没有在 H800/D2 重新校准，吞吐是当前 H800 推理实测。
深度 8 独立面板 B2/B8 有已记录的外部并发风险；组合原型含 shared coda，其优势不能全部归于剪枝。</div>
<div class="box">新增组保留计时前后的外部 GPU 进程见证，方法与对应 AR 任一侧观测到并发都会标注。
空列表仅说明这两个采样时刻没有观测到其他进程，不能证明整段执行完全无干扰；缺失见证会在 audit.json 中列出。固定条目不会因并发风险被静默删掉或重复计时。</div>
<div class="box">执行完成与方法成功分别核对：全部冻结批次及各方法的成功、token 漂移、已分类失败或容量预检均有记录，
且完整结果与进程终态一致，才算该档测速完成。失败档位不会因此获得正式加速点；论文目标仍单独判定。</div>
<div class="box"><b>全部面板进度</b><p class="muted">每面板跨七档合计 64 批。点击一行查看对应曲线；
“测速档已核验”允许保留明确失败，“完整成功 baseline 档”只计九个 baseline 的完整成功结果。</p>
<div class="scroll"><table><thead><tr><th>模型</th><th>面板深度标签</th><th>负载</th><th>已归档批</th><th>测速档已核验</th><th>完整成功 baseline 档</th><th>执行状态</th></tr></thead><tbody id="panelOverview"></tbody></table></div></div>
<div class="box"><label>模型 <select id="model"><option value="huginn-3.5b">Huginn-3.5B</option><option value="ouro-1.4b">Ouro-1.4B</option></select></label>
<label>草稿深度 <select id="draft"><option>2</option><option>4</option><option>8</option><option>1</option></select></label>
<label>面板 <select id="panel"><option value="independent">独立</option><option value="historical">历史</option></select></label>
<label><input id="partial" type="checkbox">显示进行中的临时点</label><p id="progress"></p></div>
<div class="plots"><div class="box"><b>输出吞吐量 · token/s</b><svg id="throughput" viewBox="0 0 650 370"></svg></div>
<div class="box"><b>相对同卡 SGLang AR 的加速</b><svg id="speedup" viewBox="0 0 650 370"></svg></div></div>
<div class="box" id="legend"></div><div class="box scroll"><table><thead><tr><th>B</th><th>批进度</th><th>方法</th><th>状态</th><th>成功/匹配组</th><th>输出 token/s</th><th>同组 AR 倍率</th></tr></thead><tbody id="rows"></tbody></table></div>
<p><a href="audit.json">完整核验与状态</a> · <a href="README.md">实验协议和限制</a> · <a href="available-depths.html">已完成深度的观测比较</a> · <a href="HUGINN_D2_INDEPENDENT.md">深度 2 独立面板完整汇总</a> · <a href="WORK_DIAGNOSTICS.md">大 batch 工作量诊断</a> · <a href="recovery-v3/carried-bindings-receipt.json">复用计时绑定证据</a></p>
<script id="data" type="application/json">@@DATA@@</script><script>
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);
const names=['ar','wavefront','loopspec','loopspec_dual','copyloop','loopcache1','loopcache2','loopcache3','loopfill','packloop','forest_full','forest'];
const colors=['#45556c','#1479c9','#d17613','#8a52bf','#159277','#b14a69','#5e7f13','#5b72a5','#d24830','#ac7b22','#2024a8','#bf22a0'];
const hidden=new Set(),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const label=m=>m==='forest_full'?'组合原型 full（含 shared coda）':m==='forest'?'组合原型 forest（含 shared coda）':m;
const fmt=n=>Number.isFinite(n)?n.toFixed(3):'—';
function showOverview(){let panels=new Map();
for(let c of D.cells){let key=JSON.stringify([c.model,c.draft,c.workload]);
if(!panels.has(key))panels.set(key,{model:c.model,draft:c.draft,workload:c.workload,cells:[]});panels.get(key).cells.push(c);}
let ordered=[...panels.values()].sort((a,b)=>a.model.localeCompare(b.model)||a.draft-b.draft||(a.workload==='independent'?0:1)-(b.workload==='independent'?0:1));
$('panelOverview').innerHTML=ordered.map(p=>{let cells=p.cells,groups=cells.reduce((s,c)=>s+c.groups,0),expected=cells.reduce((s,c)=>s+c.expected_groups,0);
let measured=cells.filter(c=>c.execution_coverage?.measurements_complete===true).length;
let successful=cells.reduce((s,c)=>s+names.slice(1,10).filter(m=>c.methods[m]?.tier_complete===true).length,0);
let state=measured===7&&cells.length===7?'全部测速执行完成':cells.some(c=>c.terminal_status==='failed_before_full_result'||c.preparation_stage==='input_blocked')?'含未完成失败，详见逐档状态':groups?'已有结果，仍有未完成档位':'尚无完整批结果';
return `<tr data-model="${esc(p.model)}" data-draft="${p.draft}" data-panel="${esc(p.workload)}" style="cursor:pointer"><td>${esc(p.model)}</td><td>${p.draft}</td><td>${p.workload==='independent'?'独立':'历史'}</td><td>${groups}/${expected}</td><td>${measured}/${cells.length}</td><td>${successful}/${cells.length*9}</td><td>${state}</td></tr>`;}).join('');
for(let row of $('panelOverview').querySelectorAll('tr'))row.onclick=()=>{$('model').value=row.dataset.model;$('draft').value=row.dataset.draft;$('panel').value=row.dataset.panel;update();};}
function chart(id,cells,ratio){let svg=$(id),out=[],maximum=ratio?1:0,series=[];
for(let m of names){if(hidden.has(m))continue;let points=cells.map(c=>({c,v:c.methods[m]})).filter(p=>p.v&&p.v.tokens_per_second!==null&&p.v.matched_groups===p.v.completed_groups&&(p.v.tier_complete||$('partial').checked));
points=points.map(p=>({...p,y:ratio?p.v.provisional_speedup:p.v.tokens_per_second}));if(points.length){maximum=Math.max(maximum,...points.map(p=>p.y));series.push({m,points});}}
maximum=maximum*1.15||1;const x=b=>55+Math.log2(b)*90,y=v=>310-v/maximum*260;
for(let i=0;i<=5;i++){let v=maximum*i/5;out.push(`<path d="M55 ${y(v)} H610" stroke="#dce4ec"/><text x="49" y="${y(v)+4}" text-anchor="end" font-size="11">${v.toFixed(ratio?1:0)}</text>`);}
for(let b of [1,2,4,8,16,32,64])out.push(`<text x="${x(b)}" y="334" text-anchor="middle" font-size="12">${b}</text>`);
out.push('<text x="325" y="358" text-anchor="middle" font-size="12">Batch size</text>');
for(let {m,points} of series){let color=colors[names.indexOf(m)];out.push(`<polyline points="${points.map(p=>`${x(p.c.batch)},${y(p.y)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="2"/>`);
for(let p of points)out.push(`<circle cx="${x(p.c.batch)}" cy="${y(p.y)}" r="4.5" fill="${p.v.tier_complete?color:'white'}" stroke="${color}" stroke-width="2"><title>${esc(label(m))} B${p.c.batch}: ${p.y.toFixed(3)}; ${p.v.completed_groups}/${p.v.expected_groups}组${p.v.tier_complete?'':' 临时结果'}${m==='packloop'?'; '+esc((p.c.scheduling_caveats||[]).join('；')):''}</title></circle>`);}
if(!series.length)out.push('<text x="325" y="165" text-anchor="middle" fill="#64748b">尚无完整档位；可勾选查看已有组的临时结果</text>');svg.innerHTML=out.join('');}
function update(){let cells=D.cells.filter(c=>c.model===$('model').value&&c.draft===Number($('draft').value)&&c.workload===$('panel').value).sort((a,b)=>a.batch-b.batch);
$('progress').textContent=cells.length?`本面板 ${cells.reduce((s,c)=>s+c.groups,0)}/64 组；${cells.filter(c=>c.terminal_published).length}/7 档已发布终态`:'该模型/深度不在当前请求范围内。';
$('legend').innerHTML=names.filter(m=>cells.some(c=>c.methods[m])).map(m=>`<button data-method="${m}" style="color:${colors[names.indexOf(m)]};opacity:${hidden.has(m)?0.4:1}">${esc(label(m))}</button>`).join('');
for(let b of $('legend').querySelectorAll('button'))b.onclick=()=>{hidden.has(b.dataset.method)?hidden.delete(b.dataset.method):hidden.add(b.dataset.method);update();};
let rows=[];for(let c of cells)for(let m of names){let v=c.methods[m];if(!v)continue;let status=v.capacity_precheck?'本实现完整预留量的 KV 容量预检拒绝':v.failed_groups?`已记录 ${v.failed_groups} 组失败：${[...new Set(v.failures.map(f=>f.kind))].join(', ')}`:v.matched_groups<v.completed_groups?'已记录 token 漂移，原因待归因':v.tier_complete?'完整':c.preparation_stage==='input_blocked'?'输入准备失败':c.terminal_published?'已停止，未完成该方法':v.completed_groups?'进行中':'未完成';
if(c.terminal_status==='failed_before_full_result'){let t=c.terminal_receipt||{};status+=`; 终态 ${t.returncode??'未知返回码'} / ${(t.failure||{}).kind||'未分类'} / ${(t.failure||{}).signal||''}; ${c.last_phase||''}`;}
if(m==='packloop')status+='；'+(c.scheduling_caveats||[]).join('；');
if(v.contention_risk)status+='；外部 GPU 并发风险';
let rate=v.tier_complete||$('partial').checked?v.tokens_per_second:null,speed=v.tier_complete?v.speedup:$('partial').checked?v.provisional_speedup:null;
rows.push(`<tr><td>${c.batch}${c.contention_risk?'*':''}</td><td>${c.groups}/${c.expected_groups}</td><td>${esc(label(m))}</td><td>${esc(status)}</td><td>${v.completed_groups}/${v.matched_groups}</td><td>${fmt(rate)}</td><td>${fmt(speed)}${speed!==null&&!v.tier_complete?'（临时）':''}</td></tr>`);}
$('rows').innerHTML=rows.join('');chart('throughput',cells,false);chart('speedup',cells,true);}
for(let id of ['model','draft','panel','partial'])$(id).onchange=update;showOverview();update();</script></html>'''
    page = page.replace("@@TOTAL@@", str(total)).replace("@@NEW@@", str(report["verified_published_new_groups"]))
    page = page.replace("@@TIERS@@", str(report["completed_measurement_tiers"]))
    page = page.replace("@@TIME@@", html.escape(report["observed_at"])).replace("@@DATA@@", data)
    return page


def main():
    new = audit_new(DIRECTORY)
    previous, metrics = audit_previous()
    new["reused_original_audit"] = {k: v for k, v in previous.items() if k != "checked"}
    write_json(DIRECTORY / "audit.json", new)
    (DIRECTORY / "report.html").write_text(render(new, previous, metrics))
    print(json.dumps(dict(new_published_groups=new["verified_published_new_groups"],
        reused_groups=previous["groups"], all_new_successful_outputs_match_AR=
        new["all_published_successful_outputs_match_AR"], goal_complete=False)))


if __name__ == "__main__":
    main()
