"""Run one frozen LoopFill N-ablation cell with a shared AR and KV geometry."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from bench.common import MODELS, ROOT, UPSTREAM, digest, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm, token_difference
from bench.recurrent.cell_checkpoint import CellCheckpoint
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.runtime import Request, Runtime
from scripts.audit_shared_a800 import A800
from scripts.plan_loopfill_node_ablation import BATCHES, KIND, NODES, build_plan
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, query_gpu_capacity, stage_failure, verify_upstream


RESULT = "loopfill-fixed-n-ablation-cell-v1"


def memory_fraction_for(args, cell):
    key = cell.get("model"), cell.get("batch")
    if getattr(args, "recover_kv_capacity", False):
        if key != ("ouro-2.6b", 64):
            raise ValueError("The enlarged Ouro ablation KV pool requires Ouro-2.6B B=64")
        return {"sglang_memory_fraction": 0.92}
    if key == ("huginn-3.5b", 64) and cell["workload"] == "independent":
        return {"sglang_memory_fraction": 0.92}
    return {}


def create_executor(args, plan, cell, arena):
    model = args.assets / "models" / MODELS[cell["model"]]
    options = dict(deterministic=True, native_packloop=True)
    if fraction := memory_fraction_for(args, cell).get("sglang_memory_fraction"):
        options["mem_fraction_static"] = fraction
    if cell["model"] == "huginn-3.5b":
        from bench.recurrent.sglang_huginn import load_sglang_huginn, verify_huginn_backend

        pins = verify_upstream(True)
        verify_huginn_backend(args.huginn_backend_root, loopspec_commit=pins["loopspec"],
                              copyloop_commit=pins["copyloop"])
        sys.path.insert(0, str(args.huginn_backend_root.resolve()))
        load = load_sglang_huginn
        options.update(coda_depths=cell["draft_depths"], compact_kv=True, share_prompt_kv=cell["share_prompt_kv"],
                       context=plan["context"], seed=plan["seed"])
    else:
        from bench.recurrent.sglang_ouro import load_sglang_ouro

        verify_upstream(False)
        sys.path.insert(0, str(UPSTREAM["loopspec"]))
        load = load_sglang_ouro
    try:
        return load(model, cell["target_depth"], arena["logical_slots"], arena["rows"], **options)
    finally:
        sys.path.pop(0)


def worker(args, plan, cell, arena, slots, records):
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("The ablation worker requires one leased A800")
    device = torch.cuda.get_device_properties(0)
    if (device.name, str(device.uuid)) != (A800, args.gpu_uuid.removeprefix("GPU-")):
        raise ValueError("The CUDA worker is on a different physical device")
    group = args.worker_arm
    arm = "ar" if group in ("probe", "ar") else "loopfill"
    n = None if arm == "ar" else int(group)
    options = dict(plan["options"], nodes=n) if n is not None else None
    print("Ablation stage: arena", flush=True)
    executor = create_executor(args, plan, cell, arena)
    if group == "probe":
        return 0
    runtime = Runtime(executor, cell["batch"], arena["rows"])
    warmup = [Request(f"warmup/{i}", records[key][0], 4) for i, key in enumerate(slots[0])]
    print("Ablation stage: warmup", flush=True)
    run_arm(runtime, warmup, arm, cell["draft_depths"][0], loopfill=options, target_depth=cell["target_depth"])
    torch.cuda.synchronize()
    header = dict(kind="loopfill-fixed-n-ablation-arm-v1", gpu_uuid=args.gpu_uuid, arena=arena,
                  setup=dict(arm=group, plan_sha256=args.plan_sha256, slots_sha256=cell["slots_sha256"],
                             **memory_fraction_for(args, cell)))
    with CellCheckpoint(args.worker_output, header, slots, timing=False, resume=False).open() as receipt:
        for i, keys in enumerate(slots):
            print(f"Ablation stage: slot {i}", flush=True)
            requests = [Request(paired64.request_id(i, key, lane), records[key][0], plan["tokens"])
                        for lane, key in enumerate(keys)]
            packet, ids = measure_fixed_arm(
                runtime, requests, None, arm, cell["draft_depths"][0], torch.cuda.synchronize,
                torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats,
                loopfill=options, target_depth=cell["target_depth"], require_full_batch=True,
                formal=True, shared_ar_only=True,
            )
            receipt.append([dict(samples=keys, slot=i, timing=packet, sequences=ids)])
        receipt.finish("ok")
    return 0


def validated_arm(path, args, cell, arena, slots, records, tokens, gpu_uuid, arm):
    report = read_json(path)
    if (report["kind"], report["status"], report["gpu_uuid"], report["arena"], report["setup"]) != (
        "loopfill-fixed-n-ablation-arm-v1", "ok", gpu_uuid, arena,
        dict(arm=arm, plan_sha256=args.plan_sha256, slots_sha256=cell["slots_sha256"], **memory_fraction_for(args, cell)),
    ):
        raise ValueError("Ablation arm receipt differs from the shared run")
    ar_work = cell["target_depth"] * (tokens - 1)
    for i, (row, keys) in enumerate(zip(report["cases"], slots, strict=True)):
        if row["slot"] != i or tuple(row["samples"]) != keys:
            raise ValueError("Ablation request order differs from the frozen plan")
        timing = row["timing"]
        hashes = paired64._arm_hashes(timing, keys, records, tokens, i, cell["share_prompt_kv"])
        steps = rows = 0
        for request in timing["requests"]:
            request_steps, request_rows = request["loop_steps"], request["loop_rows"]
            if (type(request_steps) is not int or type(request_rows) is not int
                    or not 0 < request_steps <= request_rows
                    or (arm == "ar" and (request_steps, request_rows) != (ar_work, ar_work))):
                raise ValueError("Invalid recurrent work counters for an ablation request")
            steps += request_steps
            rows += request_rows
        if (steps, rows) != (timing["loop_steps"], timing["loop_rows"]):
            raise ValueError("Ablation work totals differ from the per-request counters")
        if any(len(ids) != tokens or digest(ids) != expected or any(type(t) is not int or t < 0 for t in ids)
               for ids, expected in zip(row["sequences"], hashes, strict=True)):
            raise ValueError("Ablation token evidence differs from the output digest")
    return report["cases"]


def aggregate(rows, depth):
    packets = [row["timing"] for row in rows]
    decoded = sum(p["decoded_tokens"] for p in packets)
    return dict(tokens_per_second=sum(p["output_tokens"] for p in packets) / sum(p["batch_seconds"] for p in packets),
                gamma=depth * decoded / sum(p["loop_steps"] for p in packets),
                rows_per_decode_token=sum(p["loop_rows"] for p in packets) / decoded)


def arm_summary(path, rows, depth, reference):
    stats = aggregate(rows, depth)
    mismatches = []
    if reference is None:
        speedup = 1.0
    else:
        for row, ar in zip(rows, reference, strict=True):
            for lane, (method, expected) in enumerate(zip(row["sequences"], ar["sequences"], strict=True)):
                if difference := token_difference(method, expected):
                    mismatches.append(dict(slot=row["slot"], lane=lane, **difference))
        speedup = None if mismatches else stats["tokens_per_second"] / aggregate(reference, depth)["tokens_per_second"]
    return dict(status="mismatch" if mismatches else "ok", metrics=stats, speedup=speedup,
                first_differences=mismatches, sha256=sha256_file(path))


def failed_stage(log, rc):
    marker = "arena"
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("Ablation stage: "):
            marker = line.removeprefix("Ablation stage: ")
    return dict(status="failed", stage=marker, exit_code=rc, **stage_failure(log, 0, rc))


def run_parent(args, plan, cell, slots, records, gpu, fd):
    target_dir = args.directory
    result_path = target_dir / "cell.json"
    base = dict(kind=RESULT, plan_sha256=args.plan_sha256, gpu_uuid=gpu, cell=cell,
                commit=git_revision(ROOT), status="running", arms={}, **memory_fraction_for(args, cell))

    def stage(arm, ceiling):
        log = target_dir / (f"probe-n{ceiling}.log" if arm == "probe" else f"{arm}.log")
        output = log.with_suffix(".json.gz")
        command = [sys.executable, "-u", "-m", "scripts.run_loopfill_node_ablation", *sys.argv[1:],
                   "--worker-arm", arm, "--ceiling", str(ceiling), "--gpu-uuid", gpu,
                   "--worker-output", str(output)]
        with log.open("x") as stream:
            rc = subprocess.run(command, env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu},
                                stdout=stream, stderr=subprocess.STDOUT, pass_fds=(fd,)).returncode
        if rc == 0:
            return None, output
        return failed_stage(log, rc), output

    common = None
    device_bytes = query_gpu_capacity(gpu)
    rejected = base["arms"]
    for n in reversed(NODES):
        arena = cell["arenas_by_n"][str(n)]
        if arena["kv_bytes"] is not None and arena["kv_bytes"] >= device_bytes:
            rejected[str(n)] = dict(status="failed", stage="arena", kind="kv_capacity_precheck",
                                    signal=f"KV_CAPACITY_PRECHECK: {arena['kv_bytes']} bytes >= {device_bytes} bytes")
        else:
            failure, _ = stage("probe", n)
            if failure is None:
                common = n
                base["arena"] = arena
                break
            rejected[str(n)] = failure
            if failure["kind"] not in ("cuda_oom", "kv_capacity_rejected"):
                break
        write_json(result_path, base)
    if common is None:
        write_json(result_path, dict(base, status="failed"))
        return 1

    arena = base["arena"]
    arms = ["ar", *(str(n) for n in NODES if str(n) not in rejected)]
    reference = None
    for arm in arms:
        failure, path = stage(arm, common)
        if failure is not None:
            rejected[arm] = failure
            if arm == "ar":
                write_json(result_path, dict(base, status="failed"))
                return 1
        else:
            rows = validated_arm(path, args, cell, arena, slots, records, plan["tokens"], gpu, arm)
            rejected[arm] = arm_summary(path, rows, cell["target_depth"], reference)
            if arm == "ar":
                reference = rows
        write_json(result_path, base)
    ok = all(row["status"] == "ok" for row in rejected.values())
    write_json(result_path, dict(base, status="ok" if ok else "partial"))
    return 0 if ok else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--cohort", type=Path, required=True)
    cli.add_argument("--mixed64-plan", nargs=2, required=True, metavar=("PATH", "SHA256"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--model", choices=tuple(MODELS), required=True)
    cli.add_argument("--workload", choices=("historical", "independent"), required=True)
    cli.add_argument("--batch", choices=BATCHES, type=int, required=True)
    cli.add_argument("--gpu", type=int, choices=(4, 5, 6, 7), required=True)
    cli.add_argument("--huginn-backend-root", type=Path)
    cli.add_argument("--directory", type=project_path, required=True)
    cli.add_argument("--plan-only", action="store_true")
    cli.add_argument("--recover-kv-capacity", action="store_true",
                     help="Use the validated 0.92 SGLang memory fraction for an Ouro-2.6B B=64 admission retry")
    cli.add_argument("--worker-arm", choices=("probe", "ar", *map(str, NODES)), help=argparse.SUPPRESS)
    cli.add_argument("--ceiling", type=int, choices=NODES, help=argparse.SUPPRESS)
    cli.add_argument("--gpu-uuid", help=argparse.SUPPRESS)
    cli.add_argument("--worker-output", type=project_path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if (args.model == "huginn-3.5b") != bool(args.huginn_backend_root):
        cli.error("Supply the prepared Huginn backend for Huginn cells")
    worker_options = (args.ceiling, args.gpu_uuid, args.worker_output)
    if any((value is None) == bool(args.worker_arm) for value in worker_options):
        cli.error("Incomplete ablation worker controls")
    if sha256_file(args.plan) != args.plan_sha256:
        cli.error("The ablation plan checksum differs")
    plan = read_json(args.plan)
    if plan.get("kind") != KIND or digest(plan) != digest(build_plan(args.assets, args.cohort, args.mixed64_plan)):
        cli.error("The ablation plan differs from the frozen A800 inputs")
    cell, = [row for row in plan["cells"] if (row["model"], row["workload"], row["batch"])
             == (args.model, args.workload, args.batch)]
    memory_fraction_for(args, cell)
    if args.plan_only:
        print(json.dumps(cell))
        return 0
    slots = [tuple(keys) for keys in cell["samples"]]
    records, _ = paired64.load_cases(read_json(CONFIG), args.assets,
                                     args.cohort if args.workload == "independent" else None,
                                     args.model, args.workload, args.batch)
    if args.worker_arm:
        return worker(args, plan, cell, cell["arenas_by_n"][str(args.ceiling)], slots, records)
    with lease_directory(args.directory), lease_idle_gpu(args.gpu) as (gpu, fd):
        if any(args.directory.iterdir()):
            cli.error("Choose a new cell directory")
        return run_parent(args, plan, cell, slots, records, gpu, fd)


if __name__ == "__main__":
    raise SystemExit(main())
