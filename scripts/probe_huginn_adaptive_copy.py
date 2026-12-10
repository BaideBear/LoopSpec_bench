"""Single-card B1/B8/B64 smoke for budget-aware copy length; no formal64 claim."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from bench.common import MODELS, ROOT, git_revision, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_forest_mixed64 import configure_execution
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, verify_upstream

METHODS = ("copyloop", "copyloop_adaptive_p10", "copyloop_adaptive_p25",
           "copyloop_adaptive_p50", "copyloop_adaptive_load", "copyloop_online",
           "copyloop_adaptive_request")


def execution_environment(root):
    names = read_json(root / "launch.json")["execution_environment"].keys()
    return {name: os.environ.get(name) for name in names if name != "HOME"}


def gpu_apps(uuid):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
         "--format=csv,noheader"], text=True)
    return [line for line in output.splitlines() if line.startswith(uuid)]


def selected_inputs(root, batch):
    launch = read_json(root / "launch.json")
    command = next(job["command"] for job in launch["jobs"] if job["batch"] == batch)

    def option(name):
        return Path(command[command.index(name) + 1])

    frozen = option("--mixed64-plan")
    if sha256_file(frozen) != ORIGINAL_FROZEN_SHA:
        raise ValueError("Keep the original fixed64 input bytes")
    plan = read_json(option("--plan"))
    cell, = [cell for cell in plan["cells"] if
             (cell["model"], cell["draft"], cell["workload"], cell["batch"]) ==
             ("huginn-3.5b", 8, "independent", batch)]
    config = read_json(CONFIG)
    records, cases = paired64.load_cases(config=config, assets=option("--assets"),
                                         cohort=option("--cohort"), model="huginn-3.5b",
                                         workload="independent", batch=batch)
    slots = paired64.frozen_slots((frozen, ORIGINAL_FROZEN_SHA), config, "huginn-3.5b",
                                  "independent", batch, records, cases)
    return plan, cell, records, slots, option


def load_executor(root, plan, cell, option, mode):
    from bench.recurrent.sglang_huginn import load_sglang_huginn, verify_huginn_backend

    pins = verify_upstream(True)
    backend = option("--huginn-backend-root").resolve()
    backend_hash = verify_huginn_backend(backend, loopspec_commit=pins["loopspec"],
                                         copyloop_commit=pins["copyloop"])
    model = option("--assets") / "models" / MODELS["huginn-3.5b"]
    manifest = read_json(model / "benchmark_manifest.json")
    if manifest["manifest_sha256"] != cell["model_manifest_sha256"] or not manifest["weights_verified"]:
        raise ValueError("Checkpoint identity differs")
    options = dict(coda_depths=cell["arena"]["stored_readout_depths"],
        context=plan["context"], seed=plan["seed"], deterministic=mode == "deterministic",
        mem_fraction_static=.94, compact_kv=True, share_prompt_kv=False,
        native_packloop=False, unified_decode=False)
    sys.path.insert(0, str(backend))
    try:
        executor = load_sglang_huginn(model, 32, cell["arena"]["logical_slots"],
                                     cell["arena"]["rows"], **options)
    finally:
        sys.path.pop(0)
    return executor, backend_hash, options


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--gpu", type=int, default=5)
    cli.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=1)
    cli.add_argument("--slot", type=int, default=0)
    cli.add_argument("--wait-gpu-seconds", type=int, default=1800)
    cli.add_argument("--warmup-tokens", type=int, default=4)
    args = cli.parse_args()
    if (ROOT != args.root.resolve() / "repo"
            or args.output.exists()
            or not args.output.resolve().is_relative_to(ROOT / "results")):
        raise ValueError("Use a fresh H800 research output path")

    plan, cell, records, slots, option = selected_inputs(args.root, args.batch)
    if not 0 <= args.slot < len(slots):
        raise ValueError("Requested slot is outside the frozen case list")
    case = slots[args.slot]
    base = cell["arms"]["copyloop"]
    load_price = 0.10 if args.batch < 16 else 0.25 if args.batch < 32 else 0.50
    args.output.mkdir(parents=True)
    write_json(args.output / "inputs.json", dict(
        kind="huginn-adaptive-copy-smoke-v1",
        source=git_revision(ROOT), frozen_plan_sha256=ORIGINAL_FROZEN_SHA,
        batch=args.batch, slot=args.slot, samples=list(case),
        input_tokens=[list(records[key][0]) for key in case],
        tokens=128, warmup_tokens=args.warmup_tokens, methods=["ar", *METHODS],
        prices=dict(copyloop_adaptive_p10=0.10, copyloop_adaptive_p25=0.25,
                    copyloop_adaptive_p50=0.50, copyloop_adaptive_load=load_price),
        execution_environment=execution_environment(args.root),
        formal64=False, timings_per_arm=1, no_new_ar=False,
    ))
    status = dict(stage="gpu_admission", pid=os.getpid(),
                  started=datetime.now(timezone.utc).isoformat())
    write_json(args.output / "status.json", status)
    try:
        with lease_directory(args.output.with_name(args.output.name + ".lease")), \
                lease_idle_gpu(args.gpu, wait_seconds=args.wait_gpu_seconds) as (uuid, _):
            os.environ["CUDA_VISIBLE_DEVICES"] = uuid
            import torch
            if str(torch.cuda.get_device_properties(0).uuid) != uuid.removeprefix("GPU-"):
                raise ValueError("CUDA device differs from the admitted UUID")
            write_json(args.output / "status.json",
                       dict(stage="model_load", pid=os.getpid(), gpu_uuid=uuid))
            executor, backend, options = load_executor(args.root, plan, cell, option, "deterministic")
            write_json(args.output / "setup.json", dict(
                kind="huginn-adaptive-copy-smoke-v1", gpu_uuid=uuid, backend=backend,
                options=options, cell=cell, source=git_revision(ROOT),
                execution_environment=execution_environment(args.root)))

            requests = [Request(f"smoke/{i}", records[key][0], 128) for i, key in enumerate(case)]
            for method in ("ar", *METHODS):
                write_json(args.output / "status.json", dict(
                    stage="warmup", method=method, pid=os.getpid(), gpu_uuid=uuid))
                canonical_free_slot_placement(executor)
                spec = dict(base, atomic_cycles=False) if method == "ar" else base
                runtime = configure_execution(executor, cell, spec)
                warm = [Request(f"warmup/{i}", records[key][0], args.warmup_tokens)
                        for i, key in enumerate(case)]
                run_arm(runtime, warm, method, 8, target_depth=32, trace_admissions=False,
                        copy_price=load_price if method in
                        ("copyloop_adaptive_load", "copyloop_online") else None)

            packets, sequences, external = {}, {}, {}
            for method in ("ar", *METHODS):
                write_json(args.output / "status.json", dict(
                    stage="measure", method=method, pid=os.getpid(), gpu_uuid=uuid))
                canonical_free_slot_placement(executor)
                spec = dict(base, atomic_cycles=False) if method == "ar" else base
                runtime = configure_execution(executor, cell, spec)
                before = gpu_apps(uuid)
                packet, output = measure_fixed_arm(
                    runtime, requests, sequences.get("ar"), method, 8,
                    torch.cuda.synchronize, torch.cuda.max_memory_allocated,
                    torch.cuda.reset_peak_memory_stats, target_depth=32,
                    formal=True, require_full_batch=True,
                    shared_ar_only=method == "ar",
                    copy_price=load_price if method in
                    ("copyloop_adaptive_load", "copyloop_online") else None,
                )
                external[method] = dict(before=before, after=gpu_apps(uuid))
                packet["tokens_per_second"] = packet["output_tokens"] / packet["batch_seconds"]
                packet["decode_tokens_per_second"] = (
                    packet["decoded_tokens"] / packet["decode_seconds"]
                    if packet["decode_seconds"] else None)
                packets[method], sequences[method] = packet, output
                write_json(args.output / "partial.json", packets)

            exact = {method: all(a == b for a, b in
                                 zip(sequences[method], sequences["ar"], strict=True))
                     for method in METHODS}
            result = dict(
                kind="huginn-adaptive-copy-smoke-v1",
                observed_at=datetime.now(timezone.utc).isoformat(),
                gpu_uuid=uuid, source=git_revision(ROOT), packets=packets,
                exact_vs_shared_ar=exact, external_gpu_processes=external,
                caveat=f"One B{args.batch} group, one timing per arm; not formal64 and not a SOTA claim.",
            )
            write_json(args.output / "result.json", result)
            write_json(args.output / "status.json", dict(
                stage="complete", pid=os.getpid(), gpu_uuid=uuid, exact=exact,
                elapsed=time.time()))
            print(json.dumps({m: dict(tps=packets[m]["tokens_per_second"],
                                       rows=packets[m]["loop_rows_per_decoded_token"],
                                       exact=exact.get(m)) for m in METHODS}, indent=2))
    except Exception:
        import traceback
        write_json(args.output / "status.json", dict(
            stage="failed", pid=os.getpid(), traceback=traceback.format_exc(),
            observed_at=datetime.now(timezone.utc).isoformat()))
        raise


if __name__ == "__main__":
    main()
