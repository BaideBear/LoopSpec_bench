"""Complete only the fixed-batch panel, with Huginn d2 first and no GPU holders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import urllib.request

from bench.common import ROOT, digest, git_revision, read_json, write_json
from bench.recurrent.benchmark import (arena_geometry, measure_fixed_arm, method_prefills,
                                       policy_for, run_arm, cyclic_options)
from bench.recurrent.forest_costs import bind_costs
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.fixed_main_evaluation import execute as execute_cell
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.packloop_calibrate import engine_identity
from bench.recurrent.runtime import Request
from bench.recurrent.sglang_compact_kv import layer_kv_bytes
from scripts.archive_forest_groups import archive_bytes, atomic_json, durable_upload
from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_forest_mixed64 import (arm_options, configure_execution, load_executor,
                                       select_cell)
from scripts.run_h800_panel import gpu_inventory, lease_pinned_gpu
from scripts.run_shared_a800_cell import lease_directory, stage_failure

BATCHES = (64, 32, 16, 8, 4, 2, 1)
PANELS = (("huginn-3.5b", 2, "independent"), ("huginn-3.5b", 2, "historical"),
          ("huginn-3.5b", 4, "independent"), ("huginn-3.5b", 4, "historical"),
          ("huginn-3.5b", 8, "historical"),
          ("ouro-1.4b", 1, "independent"), ("ouro-1.4b", 1, "historical"))
METHODS = ("ar", *BASELINES)


def baseline_cell(original, draft, records, slots, tokens, *, excluded=()):
    """Keep fixed-depth methods fixed; extend only the requested draft label."""
    cell = deepcopy(original)
    cell["draft"] = draft
    cell["arms"] = {name: cell["arms"][name] for name in METHODS if name not in excluded}
    for name in ("loopcache2", "loopcache3"):
        cell["arms"][name]["cyclic"] = cyclic_options(name, cell["model"], draft, "matrix")
    implementations = [cell["arms"][name]["implementation"] for name in BASELINES if name not in excluded]
    rows, capacity = arena_geometry(slots, records, batch=cell["batch"],
        depth=cell["target_depth"], draft=draft, tokens=tokens,
        methods=implementations, loopfill_nodes=16, share_prompt_kv=cell["share_prompt_kv"])
    probe = Request("copyloop-capacity", (1,), tokens)
    reserve = cell["batch"] * max(49, *(policy_for(name, draft,
        depth=cell["target_depth"])(probe).max_rows
        for name in ("loopspec", "loopspec_dual") if name not in excluded))
    extra = max(0, cell["batch"] * policy_for("copyloop", draft,
        depth=cell["target_depth"])(probe).max_rows - reserve)
    capacity += extra
    rows = max(rows, reserve + extra)
    prefills = method_prefills(implementations, draft, cell["target_depth"], tokens)
    stored = sorted({cell["target_depth"]} | {d for p in prefills.values()
                                             for d in p.stored_readout_depths})
    kv_bytes = None
    if cell["model"] == "huginn-3.5b":
        kv_bytes = layer_kv_bytes((capacity,) * 2 + (capacity * 32,) * 4
                                 + (capacity * len(stored),) * 2,
                                 heads=55, key_dim=96, value_dim=96, element_bytes=2)
    cell["arena"] = dict(rows=rows, logical_slots=capacity, kv_bytes=kv_bytes,
        stored_readout_depths=stored,
        actual_readout_depths={name: p.draft_depths for name, p in prefills.items()})
    cell["execution_derivation"] = dict(kind="fixed_main_baselines_only",
        original_cell_sha256=digest(original), new_draft_extension=draft != original["draft"],
        excluded_capacity_failures=list(excluded),
        fixed_loopfill_depths=[4, 8] if cell["target_depth"] == 32 else [1, 2],
        loopspec_dual_depths=list(policy_for("loopspec_dual", draft,
                                           depth=cell["target_depth"])(probe).draft_depths))
    return cell


def selection(root, model, draft, workload, batch):
    source = root / "repo"
    return SimpleNamespace(assets=root / "runtime",
        cohort=root / "runtime/data/loopspec_bench/cohort.json",
        mixed64_plan=source / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz",
        plan=source / "results/candidate-plan.json.gz",
        evidence=source / "results/exact-input-closure.tar.gz", model=model,
        draft=4 if draft == 2 and model == "huginn-3.5b" else draft,
        workload=workload, batch=batch, mem_fraction_static=.94,
        allow_huginn_b64_costs=False, allow_ouro26_batch_estimates=False)


def prepare(args):
    root, study = args.root.resolve(), args.study.resolve()
    study.relative_to(ROOT / "results")
    if study.exists():
        raise ValueError("Preserve existing prepared studies")
    # The completed d8 independent panel is reused only with its audited evidence.
    reused = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-h800-fixed64"
    audit = read_json(reused / "audit.json")
    if not (audit["groups"] == 64 and audit["all_outputs_match"] and audit["panel_complete"]
            and audit["frozen_plan_sha256"] == ORIGINAL_FROZEN_SHA):
        raise ValueError("Existing H800 d8 independent evidence is not qualified")
    jobs = []
    hardware_memory = min(int(line.strip()) * 1024 ** 2 for line in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True).splitlines())
    study.mkdir(parents=True)
    for model, draft, workload in PANELS:
        for batch in BATCHES:
            key = f"{model}-d{draft}-{workload}-b{batch}"
            opts = selection(root, model, draft, workload, batch)
            try:
                try:
                    plan, original, records, slots, values, provenance = select_cell(opts)
                except ValueError as error:
                    if model != "huginn-3.5b" or batch != 32 or not str(error).startswith(
                            "Missing original calibration bytes: "):
                        raise
                    opts.allow_huginn_b64_costs = True
                    plan, original, records, slots, values, provenance = select_cell(opts)
                cell = baseline_cell(original, draft, records, slots, plan["tokens"])
                blocked_methods = {}
                if (model == "huginn-3.5b" and draft == 2
                        and cell["arena"]["kv_bytes"] > hardware_memory * .94):
                    blocked_methods["loopspec_dual"] = dict(kind="capacity_precheck",
                        signal="KV_CAPACITY_PRECHECK", theoretical_rows_per_request=2583,
                        full_arena_kv_bytes=cell["arena"]["kv_bytes"],
                        physical_gpu_bytes=hardware_memory, memory_fraction_static=.94,
                        message="D2 dual (2,4) full lane reserve exceeds physical KV budget; no CUDA OOM observed")
                    cell = baseline_cell(original, draft, records, slots, plan["tokens"],
                                         excluded=("loopspec_dual",))
                packet = dict(cell=cell, cost_cell=original, records=records, slots=slots,
                    values=values, provenance=provenance,
                    blocked_methods=blocked_methods,
                    plan={k: plan[k] for k in ("tokens", "context", "seed")},
                    d2_cost_transfer=(dict(source_draft=4, actual_draft=2,
                        approximation=True, measured_on_h800=False, bytes_unchanged=True,
                        scope="PackLoop scheduling inputs only; d2 execution is measured")
                        if draft == 2 else None))
                path = study / "inputs" / (key + ".json.gz")
                write_json(path, packet)
                jobs.append(dict(key=key, model=model, draft=draft, workload=workload,
                    batch=batch, groups=len(slots), input=str(path),
                    input_sha256=sha256_file(path), cell_sha256=digest(cell),
                    output=str(study / "cells" / key), stage="ready"))
            except Exception as error:
                jobs.append(dict(key=key, model=model, draft=draft, workload=workload,
                    batch=batch, groups=0, stage="input_blocked",
                    failure=dict(kind=type(error).__name__, message=str(error))))
    launch = dict(kind="h800-fixed-main-v1", code_commit=git_revision(ROOT),
        root=str(root), study=str(study), jobs=jobs, methods=METHODS,
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, tokens=128, warmup_tokens=4,
        timed_executions_per_arm_group=1, new_calibration=False, max_inference_gpus=2,
        gpu_holders_allowed=False, hardware="NVIDIA H800 PCIe", panels=PANELS,
        reused=dict(path=str(reused.relative_to(ROOT)), audit_sha256=sha256_file(reused / "audit.json"),
                    groups=64, method_tiers=63, contention_risk_batches=audit["contention_risk_batches"]),
        public_backup_prefix="ssh://gx@n32/home/gx/gs/loopspec-h800-evidence-20261206/archives/",
        created=datetime.now(timezone.utc).isoformat())
    atomic_json(study / "launch.json", launch)
    atomic_json(study / "status.json", dict(stage="prepared", completed={}, active={}))
    atomic_json(study / "archive-per-group/catalog.json", dict(groups=[], errors=[]))
    print(json.dumps(dict(cells=len(jobs), ready=sum(j["stage"] == "ready" for j in jobs),
        blocked=[j for j in jobs if j["stage"] != "ready"],
        new_groups=sum(j["groups"] for j in jobs))), flush=True)


def apps(uuid):
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                    "--format=csv,noheader"], text=True)
    return [int(p.split(",")[1]) for p in raw.splitlines() if p.split(",")[0].strip() == uuid]


def prepared_inputs(job):
    path = Path(job["input"])
    if sha256_file(path) != job["input_sha256"]:
        raise ValueError("Prepared input bytes changed")
    packet = read_json(path)
    records = {key: (tuple(value[0]), None if value[1] is None else tuple(value[1]))
               for key, value in packet["records"].items()}
    slots = tuple(tuple(case) for case in packet["slots"])
    return packet, records, slots


def worker(args):
    import torch
    launch = read_json(args.study / "launch.json")
    job, = [j for j in launch["jobs"] if j["key"] == args.key]
    if git_revision(ROOT) != launch["code_commit"]:
        raise ValueError("Prepared source changed")
    packet, records, slots = prepared_inputs(job)
    cell = packet["cell"]
    methods = [name for name in BASELINES if name not in packet["blocked_methods"]]
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != args.gpu_uuid.removeprefix("GPU-"):
        raise ValueError("Expected exactly the admitted physical device")
    output = Path(job["output"])
    def progress(stage):
        atomic_json(output.with_name(output.name + ".progress.json"), dict(stage=stage, pid=os.getpid()))
    opts = SimpleNamespace(assets=args.root / "runtime", mem_fraction_static=.94,
        huginn_backend_root=args.root / "runtime/local/huginn_backends/loopspec")
    progress("model_load")
    executor, backend_hash = load_executor(opts, packet["plan"], cell)
    identity = engine_identity(executor, cell["model"], cell["model_manifest_sha256"], backend_hash)
    packloop, transfer = bind_costs(packet["values"], identity, packet["cost_cell"],
        records, 128, read_json(CONFIG), plan_sha=ORIGINAL_FROZEN_SHA, allow_h800_transfer=True)
    header = dict(kind="h800-fixed-main-cell-v1", code_commit=launch["code_commit"],
        sources={str(p.relative_to(ROOT)): sha256_file(p) for p in
                 [*sorted((ROOT / "bench/recurrent").glob("*.py")), Path(__file__)]},
        cell=cell, tokens=128, context=packet["plan"]["context"], seed=packet["plan"]["seed"],
        input_sha256=job["input_sha256"], gpu_uuid=args.gpu_uuid,
        runtime={p: version(p) for p in ("torch", "triton", "sglang", "transformers")},
        packloop_costs=dict(packet["provenance"], **transfer),
        d2_cost_transfer=packet["d2_cost_transfer"], reference="same_gpu_sglang_ar",
        blocked_methods=packet["blocked_methods"],
        original_frozen_sha256=ORIGINAL_FROZEN_SHA, timed_executions_per_successful_arm=1,
        memory_fraction_static=.94, baseline_only=True)
    def configure(name):
        spec = cell["arms"][name]
        return spec["implementation"], configure_execution(executor, cell, spec), arm_options(cell, spec, packloop)
    progress("warmup")
    warm = [Request(f"warmup/{i}", records[k][0], 4) for i, k in enumerate(slots[0])]
    for name in ("ar", *methods):
        arm, runtime, options = configure(name)
        progress("warmup/" + name)
        run_arm(runtime, warm, arm, cell["draft"], trace_admissions=False, **options)
    torch.cuda.synchronize()
    def measure(requests, name):
        arm, runtime, options = configure(name)
        progress("measure/" + name)
        foreign_before = [pid for pid in apps(args.gpu_uuid) if pid != os.getpid()]
        placement = canonical_free_slot_placement(executor)
        before = dict(executor.readout_work) if hasattr(executor, "readout_work") else None
        timing, sequences = measure_fixed_arm(runtime, requests, None, arm, cell["draft"],
            torch.cuda.synchronize, torch.cuda.max_memory_allocated,
            torch.cuda.reset_peak_memory_stats, require_full_batch=True, formal=True,
            shared_ar_only=True, **options)
        timing["allocator_placement"] = placement
        timing["foreign_gpu_pids_before"] = foreign_before
        timing["foreign_gpu_pids_after"] = [pid for pid in apps(args.gpu_uuid) if pid != os.getpid()]
        if before is not None:
            timing["physical_readout"] = {k: executor.readout_work[k] - v for k, v in before.items()}
        return timing, sequences
    result = execute_cell(output, header, slots, records, 128, methods, measure,
        share_prompt_kv=cell["share_prompt_kv"], carry=job.get("carry"))
    progress("complete")
    return 0 if result["status"] in ("ok", "complete_with_failures") else 1


def archive_scan(root, study):
    """Archive completed groups and terminal failures; no incomplete group is called complete."""
    launch = read_json(study / "launch.json")
    directory = study / "archive-per-group"
    endpoint = (root / "archive-endpoint-independent").read_text().strip().rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    receipts, errors = [], []
    for job in launch["jobs"]:
        out = Path(job.get("output", study / "blocked" / job["key"]))
        targets = ([("inputs", [Path(job["input"])])] if job.get("input") else [])
        targets += [(p.parent.name, [out / "binding.json", *sorted(p.parent.glob("*.json*"))])
                   for p in sorted(out.glob("slot-*/complete.json.gz"))]
        terminal = study / "terminals" / (job["key"] + ".json")
        if terminal.exists():
            files = [terminal, study / "logs" / (job["key"] + ".log")]
            files += [p for p in (out / "result.json.gz", out / "binding.json",
                                  out.with_name(out.name + ".progress.json")) if p.exists()]
            if read_json(terminal).get("returncode") != 0:
                files += sorted(out.glob("slot-*/*.json*"))
            targets.append(("terminal", files))
        for slot, files in targets:
            receipt_path = directory / f"{job['key']}-{slot}.json"
            try:
                if receipt_path.exists():
                    receipt = read_json(receipt_path)
                    if sha256_file(directory / receipt["archive"]) != receipt["sha256"]:
                        raise ValueError("Archived evidence changed")
                else:
                    identity = dict(run=study.name, key=job["key"], slot=slot, batch=job["batch"],
                        execution_source=launch["code_commit"], frozen_plan_sha256=ORIGINAL_FROZEN_SHA)
                    paths = [study / "launch.json", *files]
                    if slot.startswith("slot-"):
                        sealed = unseal(out / slot / "complete.json.gz")
                        if sealed["binding_sha256"] != digest(unseal(out / "binding.json")):
                            raise ValueError("Completed group binding differs")
                    paths = list(dict.fromkeys(paths))
                    raw = archive_bytes([(str(p.relative_to(study)), p.read_bytes()) for p in paths], identity)
                    checksum = sha256(raw).hexdigest()
                    name = f"{job['key']}-{slot}-{checksum[:16]}.tar.gz"
                    (directory / name).write_bytes(raw)
                    durable_upload(opener, endpoint + "/archives/" + study.name + "-" + name, raw)
                    receipt = dict(identity=identity, archive=name, sha256=checksum, bytes=len(raw),
                        readback_verified=True, verified_at=datetime.now(timezone.utc).isoformat(),
                        url=launch["public_backup_prefix"] + study.name + "-" + name)
                    atomic_json(receipt_path, receipt)
                receipts.append(receipt)
            except Exception as error:
                # Exception text from HTTP clients can contain private bearer URLs.
                errors.append(dict(key=job["key"], slot=slot, error_type=type(error).__name__))
    atomic_json(directory / "catalog.json", dict(groups=receipts, errors=errors,
        controller_stage=read_json(study / "status.json")["stage"],
        observed_at=datetime.now(timezone.utc).isoformat()))
    return errors


def run(args):
    launch = read_json(args.study / "launch.json")
    if launch["code_commit"] != git_revision(ROOT):
        raise ValueError("Run the committed prepared source")
    if read_json(args.study / "status.json")["stage"] != "prepared":
        raise ValueError("Preserve prior controller attempts; do not repeat completed timings")
    admission_end = datetime.now(timezone.utc) + timedelta(days=2)
    state = dict(stage="running", pid=os.getpid(), active={}, completed={}, max_actual_inference_gpus=2,
                 gpu_holders_started=0, gpu_allocated_while_waiting=False)
    guard, done = threading.Lock(), threading.Event()
    def save():
        state["updated"] = datetime.now(timezone.utc).isoformat()
        atomic_json(args.study / "status.json", state)
    with guard:
        save()
    def backup():
        while not done.wait(10):
            try:
                archive_scan(args.root, args.study)
            except Exception as error:
                atomic_json(args.study / "archive-health.json", dict(error_type=type(error).__name__))
    archiver = threading.Thread(target=backup, daemon=True)
    archiver.start()
    # Jobs stay in priority order. Two workers use at most two physical devices.
    next_job = iter([j for j in launch["jobs"] if j["stage"] == "ready"])
    def replica(index):
        while True:
            with guard:
                job = next(next_job, None)
            if job is None:
                return
            while True:
                if datetime.now(timezone.utc) >= admission_end:
                    raise RuntimeError("Finite idle-device admission window expired")
                with guard:
                    state["active"][index] = dict(key=job["key"], stage="waiting_for_idle_gpu")
                    save()
                candidates = [g for g in gpu_inventory() if g["name"] == launch["hardware"]
                              and int(g["memory"]) <= 1 and int(g["utilization"]) == 0]
                if job.get("required_gpu_uuid"):
                    candidates = [g for g in candidates if g["uuid"] == job["required_gpu_uuid"]]
                lease = None
                for gpu in candidates:
                    try:
                        context = lease_pinned_gpu(gpu)
                        owned, fd = context.__enter__()
                        lease = context
                        break
                    except ValueError as error:
                        if str(error) not in ("GPU must be idle at admission",
                                              "A cell runner already owns this physical GPU"):
                            raise
                if lease is not None:
                    break
                time.sleep(5)
            try:
                out = Path(job["output"])
                log = args.study / "logs" / (job["key"] + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", "-m", "scripts.run_h800_fixed_main",
                    "--root", str(args.root), "--study", str(args.study), "--mode", "worker",
                    "--key", job["key"], "--gpu-uuid", owned]
                with lease_directory(out.with_name(out.name + ".lease")), log.open("xb") as stream:
                    child = subprocess.Popen(command, cwd=ROOT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=owned), stdout=stream,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=(fd,))
                    with guard:
                        state["active"][index] = dict(key=job["key"], stage="inference",
                            gpu_uuid=owned, worker_pid=child.pid)
                        save()
                    rc = child.wait()
                terminal = dict(key=job["key"], returncode=rc, gpu_uuid=owned,
                    groups=len(list(out.glob("slot-*/complete.json.gz"))),
                    blocked_methods=read_json(job["input"])["blocked_methods"],
                    failure=stage_failure(log, 0, rc) if rc else None)
                if (out / "result.json.gz").exists():
                    packet = unseal(out / "result.json.gz")
                    terminal["status"] = packet["status"]
                    if packet["gpu_uuid"] != owned or digest(packet["cell"]) != job["cell_sha256"]:
                        raise ValueError("Completed cell binding differs")
                atomic_json(args.study / "terminals" / (job["key"] + ".json"), terminal)
                with guard:
                    state["completed"][job["key"]] = terminal
                    state["active"].pop(index, None)
                    save()
            finally:
                lease.__exit__(None, None, None)
    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(replica, (0, 1)))
        state["stage"] = "complete" if all(j["stage"] == "ready" for j in launch["jobs"]) and all(
            t["returncode"] == 0 and t.get("status") == "ok" and not t["blocked_methods"]
            for t in state["completed"].values()) else "complete_with_failures"
    except BaseException as error:
        state.update(stage="controller_failed", failure=dict(kind=type(error).__name__, message=str(error)))
        raise
    finally:
        done.set()
        archiver.join()
        with guard:
            save()
        archive_scan(args.root, args.study)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--mode", choices=("prepare", "run", "worker"), required=True)
    cli.add_argument("--key")
    cli.add_argument("--gpu-uuid")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    args.root, args.study = args.root.resolve(), args.study.resolve()
    if args.mode == "run":
        with lease_directory(args.study / "controller.lease"):
            return run(args)
    return {"prepare": prepare, "run": run, "worker": worker}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
