"""Finite A800 rescue screen before expiry; keep it separate from H800."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import traceback
import urllib.request

from bench.common import ROOT, digest, git_revision, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.forest_evaluation import seal, unseal, validate_arm
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.pinned_metadata import set_pinned_metadata
from bench.recurrent.runtime import Request
from scripts.a800_failure import memory_failure
from scripts.archive_forest_groups import archive_bytes, atomic_json, durable_upload
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.probe_huginn_operator_modes import gpu_apps, load_executor
from scripts.run_forest_mixed64 import configure_execution, protected_execution_cell
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu

METHODS = ("wavefront", "huginn_sparse_chain", "huginn_progress_chain", "huginn_credit_chain")
ALL_METHODS = (*METHODS, "loopspec", "loopspec_dual", "forest_full",
               "forest_full_selected", "huginn_progress_chain_selected",
               "huginn_birth_chain_selected", "huginn_shared_chain",
               "huginn_shared_progress_chain")
DEADLINE = datetime.fromisoformat("2026-12-06T14:25:04+08:00")


def archive(args, method, status):
    identity = dict(run=args.output.name, key=f"a800-b{args.batch}-{method}",
        slot=f"slot-{args.source_slot:02d}", batch=args.batch, execution_source=git_revision(ROOT),
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA)
    files = [(str(p.relative_to(args.output)), p.read_bytes())
             for p in sorted((args.output/method).rglob("*")) if p.is_file()]
    files += [(p.name, p.read_bytes()) for p in sorted(args.output.iterdir())
              if p.is_file() and p.name != "status.json"]
    raw = archive_bytes(files, identity)
    checksum = sha256(raw).hexdigest()
    filename = f"a800-b{args.batch}-{method}-{checksum[:16]}.tar.gz"
    # Reuse the already working private endpoint entirely on the old host.
    # Never copy its URL/token into the public packet or tool output.
    prefix = read_json(args.source_run/"launch.json")["backup_prefix"]
    backup_filename = ROOT.parent.name+"-"+filename
    durable_upload(urllib.request.build_opener(urllib.request.ProxyHandler({})),
                   prefix+backup_filename, raw)
    destination = args.output/"archive-per-group"
    (destination/filename).write_bytes(raw)
    receipt = dict(identity=identity, archive=filename, sha256=checksum, bytes=len(raw),
        status=status, readback_verified=True, independent_backup=True,
        backup_file_name=backup_filename,
        backup_endpoint_source="existing_private_source_run_launch")
    if (destination/(method+".json")).exists():
        raise ValueError("Preserve published arm receipts")
    atomic_json(destination/(method+".json"), receipt)
    atomic_json(destination/"catalog.json", dict(groups=[read_json(p)
        for p in destination.glob("*.json") if p.stem not in ("catalog", "github-publication")],
        errors=[]))
    if args.publish_root is not None:
        shared = args.publish_root/"archive-per-group"
        shared.mkdir(parents=True, exist_ok=True)
        target = shared/filename
        if target.exists() and target.read_bytes() != raw:
            raise ValueError("Never overwrite an aggregate archive")
        target.write_bytes(raw)
        receipt_name = identity["key"]+"-"+identity["slot"]+".json"
        if (shared/receipt_name).exists():
            raise ValueError("Aggregate receipt already exists; never repeat a timed group")
        atomic_json(shared/receipt_name, receipt)
        atomic_json(shared/"catalog.json", dict(groups=[read_json(p)
            for p in sorted(shared.glob("*.json"))
            if p.stem not in ("catalog", "github-publication")], errors=[]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--batch", type=int, default=64, choices=(16, 32, 64))
    cli.add_argument("--source-slot", type=int, default=0)
    cli.add_argument("--publish-root", type=Path)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--wait-gpu-seconds", type=int, default=0)
    cli.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=list(METHODS))
    args = cli.parse_args()
    if len(args.methods) != len(set(args.methods)):
        raise ValueError("Every selected configuration is timed once")
    birth = "huginn_birth_chain_selected" in args.methods
    if birth and args.methods != ["huginn_birth_chain_selected"]:
        raise ValueError("Birth-only checkpoint banks need their own declared screen")
    coda_depths = [4, 16, 24, 32] if birth else [8, 16, 24, 32]
    if (args.output.exists() or not args.output.resolve().is_relative_to(ROOT/"results")
            or (args.publish_root is not None and not args.publish_root.resolve().is_relative_to(ROOT/"results"))
            or datetime.now(timezone.utc) >= DEADLINE):
        raise ValueError("Use a new output and leave a ten-minute expiry backup margin")
    launch = read_json(args.source_run/"launch.json")
    job, = [j for j in launch["jobs"] if j["batch"] == args.batch]
    command = job["command"]
    def option(name):
        return Path(command[command.index(name)+1])
    if args.assets != option("--assets") or sha256_file(option("--mixed64-plan")) != ORIGINAL_FROZEN_SHA:
        raise ValueError("Preserve original assets and frozen plan")
    config, plan = read_json(CONFIG), read_json(option("--plan"))
    records, cases = paired64.load_cases(config, args.assets, option("--cohort"),
                                        "huginn-3.5b", "independent", args.batch)
    slots = paired64.frozen_slots((option("--mixed64-plan"), ORIGINAL_FROZEN_SHA),
        config, "huginn-3.5b", "independent", args.batch, records, cases)
    if not 0 <= args.source_slot < len(slots):
        raise ValueError("Use only the original frozen quota's slots")
    case = slots[args.source_slot]
    original, = [c for c in plan["cells"] if
        (c["model"], c["draft"], c["workload"], c["batch"]) ==
        ("huginn-3.5b", 8, "independent", args.batch)]
    cell = protected_execution_cell(original, 64)
    previous = Path(job["output"])
    binding, ar = unseal(previous/"binding.json"), unseal(previous/f"slot-{args.source_slot:02d}/ar.json.gz")
    validate_arm(ar, case, records, 128, args.source_slot, False)
    if (ar["key"]["binding_sha256"] != digest(binding) or binding["seed"] != 20261125
            or binding["context"] != 2048 or binding["tokens"] != 128
            or binding["cell"]["model_manifest_sha256"] != cell["model_manifest_sha256"]):
        raise ValueError("Existing same-card SGLang AR differs from frozen target")
    cell = deepcopy(cell)
    cell["arena"]["stored_readout_depths"] = coda_depths
    spec = deepcopy(cell["arms"]["wavefront"])
    args.output.mkdir(parents=True)
    (args.output/"archive-per-group").mkdir()
    atomic_json(args.output/"archive-per-group/catalog.json", dict(groups=[], errors=[]))
    seal(args.output/"reference-binding.json", binding)
    seal(args.output/"reference-ar.json.gz", ar)
    write_json(args.output/"inputs.json", dict(source=git_revision(ROOT), hardware="A800",
        formal64=False, frozen_plan_sha256=ORIGINAL_FROZEN_SHA, batch=args.batch, source_slot=args.source_slot,
        samples=list(case), input_tokens=[list(records[k][0]) for k in case],
        methods=args.methods, output_tokens=128, warmup=4, timings_per_successful_arm=1,
        no_new_ar=True, no_new_calibration=True, source_run=str(args.source_run),
        reference_gpu_uuid=binding["gpu_uuid"], reference_binding_sha256=digest(binding),
        coda_depths=coda_depths,
        method_features={name:dict(shared_coda=name.startswith(("forest_full", "huginn_shared_")),
            tree=name.startswith("forest_full"), suffix_capability=name.startswith("forest_full"),
            selective_vocabulary=name.endswith("_selected")) for name in args.methods},
        source_dependencies="clean pinned submodules linked from existing A800 checkout",
        start_new_arm_before=DEADLINE.isoformat()))
    stage, method = "gpu_admission", "setup"
    try:
        with lease_directory(args.output.with_name(args.output.name+".lease")), lease_idle_gpu(
                args.gpu, wait_seconds=args.wait_gpu_seconds) as (uuid, _):
            if uuid != binding["gpu_uuid"]:
                raise ValueError("Use the existing AR's physical A800")
            os.environ["CUDA_VISIBLE_DEVICES"] = uuid
            import torch
            props = torch.cuda.get_device_properties(0)
            if "A800" not in props.name or str(props.uuid) != uuid.removeprefix("GPU-"):
                raise ValueError("Actual hardware differs from the A800 control")
            stage = "model_load"
            write_json(args.output/"status.json", dict(stage=stage, pid=os.getpid()))
            executor, backend, options = load_executor(args.assets, plan, cell, option, "deterministic")
            uploader = set_pinned_metadata(executor, True)
            profiles = {}
            for name in args.methods:
                base = name.removesuffix("_selected")
                profile = deepcopy(cell["arms"].get(base, spec))
                implementation = profile["implementation"] if base in cell["arms"] else base
                profiles[name] = dict(spec=profile, implementation=implementation,
                    forest=profile.get("config") if base == "forest_full" else None,
                    loopfill=profile.get("loopfill") if base == "forest_full" else None,
                    selective_vocabulary=name.endswith("_selected"))
            header = dict(source=git_revision(ROOT), hardware=props.name, gpu_uuid=uuid,
                backend=backend, options=options, cell=cell, spec=spec, pinned_metadata=True,
                method_profiles=profiles,
                reference_binding_sha256=digest(binding), formal64=False)
            write_json(args.output/"setup.json", header)
            for method in args.methods:
                if datetime.now(timezone.utc) >= DEADLINE:
                    stage = "deadline_precheck"
                    raise TimeoutError("Stop new measurements before expiry backup margin")
                directory = args.output/method
                directory.mkdir()
                stage = "warmup4"
                write_json(args.output/"status.json", dict(stage=stage, method=method, pid=os.getpid()))
                profile = profiles[method]
                selected = profile["selective_vocabulary"]
                if selected:
                    executor.bridge.install_selective_logits()
                executor.selective_logits = selected
                canonical_free_slot_placement(executor)
                runtime = configure_execution(executor, cell, profile["spec"])
                warmup = [Request(f"warmup/{i}", records[k][0], 4) for i, k in enumerate(case)]
                run_arm(runtime, warmup, profile["implementation"], 8, target_depth=32,
                    trace_admissions=False, forest=profile["forest"], loopfill=profile["loopfill"])
                canonical_free_slot_placement(executor)
                runtime = configure_execution(executor, cell, profile["spec"])
                requests = [Request(paired64.request_id(args.source_slot, k, i), records[k][0], 128)
                            for i, k in enumerate(case)]
                before, physical = gpu_apps(uuid), dict(executor.readout_work)
                uploaded = uploader.snapshot()
                key = dict(binding_sha256=digest(header), slot=args.source_slot, arm=method,
                    request_ids=[r.request_id for r in requests],
                    input_sha256=[digest(r.prompt) for r in requests], tokens=128)
                stage = "measure_once"
                seal(directory/"attempt.json", dict(key=key, status="started"))
                write_json(args.output/"status.json", dict(stage=stage, method=method, pid=os.getpid()))
                timing, sequences = measure_fixed_arm(runtime, requests, None, profile["implementation"], 8,
                    torch.cuda.synchronize, torch.cuda.max_memory_allocated,
                    torch.cuda.reset_peak_memory_stats, target_depth=32, require_full_batch=True,
                    formal=True, shared_ar_only=True, forest=profile["forest"], loopfill=profile["loopfill"])
                timing["physical_readout"] = {k:executor.readout_work[k]-v for k,v in physical.items()}
                arm = dict(key=key, timing=timing, sequences=sequences)
                validate_arm(arm, case, records, 128, args.source_slot, False)
                seal(directory/"arm.json.gz", arm)
                differences = [next((dict(index=i, actual=a, ar=b) for i, (a,b) in
                    enumerate(zip(seq, ref, strict=True)) if a != b), None)
                    for seq, ref in zip(sequences, ar["sequences"], strict=True)]
                write_json(directory/"validation.json", dict(matched=not any(differences),
                    first_differences=differences, external_gpu_pids_before=before,
                    external_gpu_pids_after=gpu_apps(uuid), uploads_before=uploaded,
                    uploads_after=uploader.snapshot(), timed_executions=1,
                    tokens_per_second=timing["output_tokens"]/timing["batch_seconds"]))
                stage = "archive"
                archive(args, method, "complete")
            write_json(args.output/"status.json", dict(stage="complete", arms=len(args.methods),
                gpu_holders_started=0, formal64=False))
    except BaseException as error:
        name = method+"-failed"
        text = f"{type(error).__name__}: {error}"
        write_json(args.output/name/"failure.json", dict(stage=stage, error=text,
            original_failure_signal=memory_failure(text), traceback=traceback.format_exc()))
        archive(args, name, "failed")
        write_json(args.output/"status.json", dict(stage="failed", method=method))
        raise


if __name__ == "__main__":
    main()
