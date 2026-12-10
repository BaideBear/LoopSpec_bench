"""Two predeclared tree-free policies on one original B64 slot; no new AR."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import traceback
import urllib.request

from bench.common import ROOT, digest, git_revision, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.forest_evaluation import seal, validate_arm
from bench.recurrent.pinned_metadata import set_pinned_metadata
from bench.recurrent.runtime import Request
from scripts.a800_failure import memory_failure
from scripts.archive_forest_groups import archive_bytes, atomic_json, durable_upload
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.probe_huginn_operator_modes import (
    execution_environment, gpu_apps, load_executor, selected_inputs)
from scripts.report_h800_fixed_main import contents, sealed
from scripts.run_forest_mixed64 import configure_execution
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu

METHODS = ("huginn_sparse_chain", "huginn_progress_chain")
CONTROL = ROOT/"docs/research/global_speculation_forest/experiments/20261206-huginn-pinned-metadata/group-archives"


def reference(records, case):
    receipt = read_json(CONTROL/"b64-pinned-slot-00.json")
    files = contents(CONTROL/receipt["archive"], receipt)
    setup = json.loads(files["pinned/setup.json"])
    arms = {}
    binding = sealed("binding.json", files["pinned/timing/binding.json"])
    for method in ("ar", "wavefront", "forest_full"):
        arm = sealed("arm.json.gz", files[f"pinned/timing/slot-00/{method}.json.gz"])
        validate_arm(arm, case, records, 128, 0, False)
        if arm["key"]["binding_sha256"] != digest(binding):
            raise ValueError("Archived control arm lost its binding")
        arms[method] = arm
    if (receipt["identity"]["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
            or not receipt["readback_verified"] or setup["tokens"] != 128
            or setup["mode"] != "pinned" or not setup["options"]["deterministic"]
            or setup["options"]["share_prompt_kv"]):
        raise ValueError("Archived control scope changed")
    if any(arm["sequences"] != arms["ar"]["sequences"] for arm in arms.values()):
        raise ValueError("Reference outputs differ")
    return dict(receipt=receipt, setup=setup, arms=arms)


def archive(args, name, status):
    directory = args.output/name
    identity = dict(run=args.output.name, key=name, slot="slot-00", batch=64,
        execution_source=git_revision(ROOT), frozen_plan_sha256=ORIGINAL_FROZEN_SHA)
    files = [(str(p.relative_to(args.output)), p.read_bytes())
             for p in sorted(directory.rglob("*")) if p.is_file()]
    files += [(name, (args.output/name).read_bytes()) for name in ("inputs.json", "setup.json")
              if (args.output/name).exists()]
    raw = archive_bytes(files, identity)
    checksum = sha256(raw).hexdigest()
    filename = f"{name}-{checksum[:16]}.tar.gz"
    endpoint = (args.root/"archive-endpoint-independent").read_text().strip().rstrip("/")
    durable_upload(urllib.request.build_opener(urllib.request.ProxyHandler({})),
                   endpoint+"/archives/"+filename, raw)
    destination = args.output/"archive-per-group"
    (destination/filename).write_bytes(raw)
    receipt = dict(identity=identity, archive=filename, sha256=checksum, bytes=len(raw),
        status=status, readback_verified=True,
        backup_prefix="ssh://gx@n32/home/gx/gs/loopspec-h800-evidence-20261206/archives/")
    if (destination/(name+".json")).exists():
        raise ValueError("Never replace a completed archive")
    atomic_json(destination/(name+".json"), receipt)
    atomic_json(destination/"catalog.json", dict(groups=[
        read_json(p) for p in destination.glob("*.json")
        if p.stem not in ("catalog", "github-publication")], errors=[]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--wait-gpu-seconds", type=int, default=1800)
    args = cli.parse_args()
    if (ROOT != args.root.resolve()/"research/repo" or args.output.exists()
            or not args.output.resolve().is_relative_to(ROOT/"results")):
        raise ValueError("Use a new H800 research output path; preserve all old runs")
    plan, original_cell, records, slots, option = selected_inputs(args.root, 64)
    case = slots[0]
    control = reference(records, case)
    # Four separate coda banks, as in the control. Replace unused D4 with D24;
    # this is an explicit policy checkpoint change, not an equivalent work claim.
    cell = deepcopy(original_cell)
    cell["arena"]["stored_readout_depths"] = [8, 16, 24, 32]
    spec = deepcopy(cell["arms"]["wavefront"])
    args.output.mkdir(parents=True)
    (args.output/"archive-per-group").mkdir()
    atomic_json(args.output/"archive-per-group/catalog.json", dict(groups=[], errors=[]))
    write_json(args.output/"inputs.json", dict(source=git_revision(ROOT), formal64=False,
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, batch=64, source_slot=0, samples=list(case),
        input_tokens=[list(records[k][0]) for k in case], tokens=128, warmup=4,
        methods=list(METHODS), timings_per_successful_arm=1, no_new_ar=True,
        no_new_calibration=True, reference_receipt=control["receipt"],
        control_readout_depths=original_cell["arena"]["stored_readout_depths"],
        candidate_readout_depths=[8, 16, 24, 32], tree=False, suffix=False, shared_coda=False,
        execution_environment=execution_environment(args.root)))
    stage, method = "gpu_admission", "setup-failure"
    try:
        write_json(args.output/"status.json", dict(stage=stage, pid=os.getpid(),
            wait_gpu_seconds=args.wait_gpu_seconds, gpu_holders_started=0))
        with lease_directory(args.output.with_name(args.output.name+".lease")), lease_idle_gpu(
                args.gpu, wait_seconds=args.wait_gpu_seconds) as (uuid, _):
            if uuid != control["setup"]["gpu_uuid"]:
                raise ValueError("Use the archived control's physical GPU")
            os.environ["CUDA_VISIBLE_DEVICES"] = uuid
            import torch
            if str(torch.cuda.get_device_properties(0).uuid) != uuid.removeprefix("GPU-"):
                raise ValueError("CUDA device differs from archived controls")
            stage = "model_load"
            write_json(args.output/"status.json", dict(stage=stage, pid=os.getpid()))
            executor, backend, options = load_executor(args.root, plan, cell, option, "deterministic")
            uploader = set_pinned_metadata(executor, True)
            setup = dict(source=git_revision(ROOT), cell=cell, options=options, backend=backend,
                gpu_uuid=uuid, pinned_metadata=True, spec=spec,
                control_archive_sha256=control["receipt"]["sha256"])
            write_json(args.output/"setup.json", setup)
            for method in METHODS:
                destination = args.output/method
                destination.mkdir()
                stage = "warmup4"
                write_json(args.output/"status.json", dict(stage=stage, method=method, pid=os.getpid()))
                canonical_free_slot_placement(executor)
                runtime = configure_execution(executor, cell, spec)
                warmup = [Request(f"warmup/{i}", records[k][0], 4) for i, k in enumerate(case)]
                run_arm(runtime, warmup, method, 8, target_depth=32, trace_admissions=False)
                canonical_free_slot_placement(executor)
                runtime = configure_execution(executor, cell, spec)
                requests = [Request(paired64.request_id(0, k, i), records[k][0], 128)
                            for i, k in enumerate(case)]
                before, uploaded = gpu_apps(uuid), uploader.snapshot()
                key = dict(binding_sha256=digest(setup), slot=0, arm=method,
                    request_ids=[r.request_id for r in requests],
                    input_sha256=[digest(r.prompt) for r in requests], tokens=128)
                stage = "measure_once"
                seal(destination/"attempt.json", dict(key=key, status="started"))
                write_json(args.output/"status.json", dict(stage=stage, method=method, pid=os.getpid()))
                packet, sequences = measure_fixed_arm(runtime, requests, None, method, 8,
                    torch.cuda.synchronize, torch.cuda.max_memory_allocated,
                    torch.cuda.reset_peak_memory_stats, target_depth=32, require_full_batch=True,
                    formal=True, shared_ar_only=True)
                arm = dict(key=key, timing=packet, sequences=sequences)
                validate_arm(arm, case, records, 128, 0, False)
                seal(destination/"arm.json.gz", arm)
                differences = [next((dict(index=i, actual=a, ar=b) for i, (a, b) in
                    enumerate(zip(seq, ref, strict=True)) if a != b), None)
                    for seq, ref in zip(sequences, control["arms"]["ar"]["sequences"], strict=True)]
                write_json(destination/"validation.json", dict(matched=not any(differences),
                    first_differences=differences, external_gpu_pids_before=before,
                    external_gpu_pids_after=gpu_apps(uuid), uploads_before=uploaded,
                    uploads_after=uploader.snapshot(), timed_executions=1,
                    tokens_per_second=packet["output_tokens"]/packet["batch_seconds"]))
                stage = "archive"
                archive(args, method, "complete")
            write_json(args.output/"status.json", dict(stage="complete", arms=2,
                formal64=False, gpu_holders_started=0))
    except BaseException as error:
        text = f"{type(error).__name__}: {error}"
        failure_name = method+"-failed"
        write_json(args.output/failure_name/"failure.json", dict(stage=stage, error=text,
            original_failure_signal=memory_failure(text), traceback=traceback.format_exc()))
        archive(args, failure_name, "failed")
        write_json(args.output/"status.json", dict(stage="failed", method=method))
        raise


if __name__ == "__main__":
    main()
