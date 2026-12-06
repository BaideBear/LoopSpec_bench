"""Finite same-card SGLang operator-mode study with an identical-state core witness.

Selected ordinary-DECODE policies only. This is not a new formal64 panel and
does not qualify native PackLoop or cyclic attention under relaxed operators.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

from bench.common import MODELS, ROOT, git_revision, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.forest_evaluation import execute_cell
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.runtime import Request
from scripts.a800_failure import memory_failure
from scripts.archive_forest_groups import archive_bytes, atomic_json, durable_upload
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_forest_mixed64 import configure_execution, protected_execution_cell
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, verify_upstream
from bench.recurrent.operator_witness import capture_decode_core, compare_witnesses, replay_core_witness

MODES = ("deterministic", "native")
METHODS = ("ar", "wavefront", "loopspec", "loopspec_dual", "copyloop", "forest_full")


def execution_environment(root):
    """Record the named runtime settings without capturing unrelated credentials."""
    names = read_json(root / "launch.json")["execution_environment"].keys()
    return {name: os.environ.get(name) for name in names if name != "HOME"}


def selected_inputs(root, batch):
    launch = read_json(root / "launch.json")
    command = next(job["command"] for job in launch["jobs"] if job["batch"] == batch)

    def option(name):
        return Path(command[command.index(name) + 1])

    frozen = option("--mixed64-plan")
    if sha256_file(frozen) != ORIGINAL_FROZEN_SHA:
        raise ValueError("Keep the original fixed64 input bytes")
    plan = read_json(option("--plan"))
    original, = [cell for cell in plan["cells"] if
        (cell["model"], cell["draft"], cell["workload"], cell["batch"]) ==
        ("huginn-3.5b", 8, "independent", batch)]
    cell = protected_execution_cell(original, 64)
    config = read_json(CONFIG)
    records, cases = paired64.load_cases(config, option("--assets"), option("--cohort"),
                                        "huginn-3.5b", "independent", batch)
    slots = paired64.frozen_slots((frozen, ORIGINAL_FROZEN_SHA), config, "huginn-3.5b",
                                  "independent", batch, records, cases)
    return plan, cell, records, slots[:1], option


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



def gpu_apps(gpu):
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                   "--format=csv,noheader,nounits"], text=True)
    return [int(line.split(",")[1].strip()) for line in raw.splitlines()
            if line.split(",")[0].strip() == gpu
            and int(line.split(",")[1].strip()) != os.getpid()]


def worker(args, plan, cell, records, slots, option):
    mode = args.worker_mode
    destination = args.output / mode
    with lease_directory(destination.with_name(mode + ".lease")), lease_idle_gpu(args.gpu, wait_seconds=60) as (gpu, _):
        if args.expected_gpu_uuid and args.expected_gpu_uuid != gpu:
            raise ValueError("Both operator modes must use the same physical GPU")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        import torch
        if str(torch.cuda.get_device_properties(0).uuid) != gpu.removeprefix("GPU-"):
            raise ValueError("CUDA device differs from the admitted UUID")
        destination.mkdir(parents=True)
        progress = destination / "driver-progress.json"
        write_json(progress, dict(stage="model_load", mode=mode, gpu_uuid=gpu))
        executor, backend_hash, options = load_executor(args.root, plan, cell, option, mode)
        profiles = {name:deepcopy(cell["arms"][name]) for name in METHODS}
        header = dict(kind="huginn-ordinary-operator-modes-v2", mode=mode,
            code_commit=git_revision(ROOT), gpu_uuid=gpu, backend_hash=backend_hash,
            options=options, cell=cell, selected_profiles=profiles, tokens=128,
            execution_environment=execution_environment(args.root),
            fixed64_plan_sha256=ORIGINAL_FROZEN_SHA, diagnostic_only=True, formal64=False,
            source_slot=0, timed_executions_per_successful_arm=1,
            runtime={name:version(name) for name in ("torch", "triton", "sglang", "transformers")},
            witness_uses_identical_captured_inputs=True,
            native_packloop_and_cyclic_modes_qualified=False)
        write_json(destination / "setup.json", header)
        warm = [Request(f"warmup/{i}", records[key][0], 4) for i,key in enumerate(slots[0])]
        witness = args.output / "deterministic/fixed-core-input.pt"
        original, seen = (capture_decode_core(executor, witness) if mode == "deterministic"
                          else (None, None))
        for name in METHODS:
            write_json(progress, dict(stage="warmup", arm=name, mode=mode, gpu_uuid=gpu))
            spec = profiles[name]
            canonical_free_slot_placement(executor)
            runtime = configure_execution(executor, cell, spec)
            run_arm(runtime, warm, spec["implementation"], 8, target_depth=32,
                    forest=spec.get("config"), loopfill=spec.get("loopfill"))
            if original is not None:
                original()
                if not seen:
                    raise ValueError("No materialized nonempty-prefix decode core captured during AR warmup")
                original = None
        write_json(progress, dict(stage="same_input_operator_witness", mode=mode, gpu_uuid=gpu))
        replay_core_witness(executor, witness, destination / "core-output.pt", args.batch)
        observations = []

        def measure(requests, name):
            spec = profiles[name]
            canonical_free_slot_placement(executor)
            runtime = configure_execution(executor, cell, spec)
            before = gpu_apps(gpu)
            packet, ids = measure_fixed_arm(runtime, requests, None, spec["implementation"], 8,
                torch.cuda.synchronize, torch.cuda.max_memory_allocated,
                torch.cuda.reset_peak_memory_stats, target_depth=32, formal=True,
                require_full_batch=True, shared_ar_only=True,
                forest=spec.get("config"), loopfill=spec.get("loopfill"))
            observations.append(dict(arm=name, external_gpu_pids_before=before,
                                      external_gpu_pids_after=gpu_apps(gpu)))
            write_json(destination / "concurrency.json", observations)
            return packet, ids

        result = execute_cell(destination / "timing", header, slots, records, 128,
                              METHODS[1:], measure, share_prompt_kv=False)
        write_json(progress, dict(stage="complete", mode=mode, gpu_uuid=gpu,
                                 result_status=result["status"]))


def archive_mode(args, mode, status):
    """Persist a small group archive plus its separate tensor evidence to n32."""
    root, directory = args.output, args.output / mode
    identity = dict(run=root.name, key=f"b{args.batch}-{mode}",
        slot="slot-00" if status == "complete" else "attempt-failed-00", batch=args.batch,
        execution_source=git_revision(ROOT), frozen_plan_sha256=ORIGINAL_FROZEN_SHA)
    files = [(str(path.relative_to(root)), path.read_bytes())
             for path in sorted(directory.rglob("*")) if path.is_file()]
    files += [("inputs.json", (root/"inputs.json").read_bytes()),
              (mode+".log", (root/(mode+".log")).read_bytes())]
    endpoint = (args.root/"archive-endpoint-independent").read_text().strip().rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    full = archive_bytes(files, identity)
    full_sha = sha256(full).hexdigest()
    full_name = f"operator-b{args.batch}-{mode}-tensors-{full_sha[:16]}.tar.gz"
    durable_upload(opener, endpoint+"/archives/"+full_name, full)
    full_receipt = dict(archive=full_name, sha256=full_sha, bytes=len(full), readback_verified=True,
        backup_prefix="ssh://gx@n32/home/gx/gs/loopspec-h800-evidence-20261206/archives/")
    compact = archive_bytes([(name, raw) for name,raw in files if not name.endswith(".pt")]
        + [("tensor-archive.json", (json.dumps(full_receipt,indent=2)+"\n").encode())], identity)
    checksum = sha256(compact).hexdigest()
    name = f"b{args.batch}-{mode}-{checksum[:16]}.tar.gz"
    durable_upload(opener, endpoint+"/archives/"+name, compact)
    destination = root / "archive-per-group"
    destination.mkdir(exist_ok=True)
    (destination/name).write_bytes(compact)
    receipt = dict(identity=identity, archive=name, sha256=checksum, bytes=len(compact),
        readback_verified=True, url=full_receipt["backup_prefix"]+name,
        tensor_archive=full_receipt, status=status)
    receipt_path = destination / (mode+".json")
    if receipt_path.exists():
        raise ValueError("Keep the existing publication receipt")
    atomic_json(receipt_path, receipt)
    groups = [json.loads(p.read_text()) for p in destination.glob("*.json")
              if p.name not in ("catalog.json", "github-publication.json")]
    atomic_json(destination/"catalog.json", dict(groups=groups, errors=[],
        controller_stage="running", observed_at=datetime.now(timezone.utc).isoformat()))



def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--batch", required=True, type=int, choices=(1,64))
    cli.add_argument("--gpu", required=True, type=int)
    cli.add_argument("--worker-mode", choices=MODES)
    cli.add_argument("--expected-gpu-uuid")
    args = cli.parse_args()
    if ROOT != args.root.resolve()/"research/repo" or not args.output.resolve().is_relative_to(ROOT/"results"):
        raise ValueError("Keep all H800 research code and results in the independent checkout")
    plan, cell, records, slots, option = selected_inputs(args.root, args.batch)
    if args.worker_mode:
        return worker(args, plan, cell, records, slots, option)
    if args.output.exists():
        raise ValueError("Keep prior study outputs")
    args.output.mkdir(parents=True)
    write_json(args.output/"inputs.json", dict(source=git_revision(ROOT),
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, batch=args.batch, samples=slots[0],
        input_tokens=[records[key][0] for key in slots[0]], groups=1, source_slot=0,
        methods=METHODS, operator_modes=MODES, output_tokens_per_request=128,
        execution_environment=execution_environment(args.root),
        excluded_warmup_tokens=4, timings_per_arm=1, no_new_calibration=True,
        scope="ordinary DECODE policies only; no native PackLoop/cyclic qualification"))
    atomic_json(args.output/"archive-per-group/catalog.json", dict(groups=[],errors=[]))
    pinned = None
    for mode in MODES:
        command = [sys.executable, "-u", "-m", "scripts.probe_huginn_operator_modes",
            "--root", str(args.root), "--output", str(args.output), "--batch", str(args.batch),
            "--gpu", str(args.gpu), "--worker-mode", mode]
        if pinned:
            command += ["--expected-gpu-uuid",pinned]
        with (args.output/(mode+".log")).open("xb") as log:
            child = subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,
                                      stdout=log,stderr=subprocess.STDOUT)
            write_json(args.output/"status.json",dict(stage="actual_work",worker_mode=mode,
                                                       pid=child.pid,gpu_holders_started=0))
            rc = child.wait()
        if rc:
            signals=[s for line in (args.output/(mode+".log")).read_text(errors="replace").splitlines()
                     if (s:=memory_failure(line))]
            failure=dict(stage="failed",mode=mode,returncode=rc,
                         failure=signals[-1] if signals else dict(kind="process_or_runtime_failure"))
            (args.output/mode).mkdir(exist_ok=True)
            write_json(args.output/mode/"failure.json",failure)
            archive_mode(args,mode,"failed")
            write_json(args.output/"status.json",failure)
            return
        setup = read_json(args.output/mode/"setup.json")
        pinned = setup["gpu_uuid"]
        if mode == MODES[-1]:
            try:
                witness = compare_witnesses(args.output)
            except (ValueError, KeyError) as error:
                failure = dict(stage="witness_invalid", mode=mode,
                               error=f"{type(error).__name__}: {error}")
                write_json(args.output/mode/"failure.json", failure)
                archive_mode(args, mode, "failed")
                write_json(args.output/"status.json", failure)
                return
            write_json(args.output/mode/"witness-comparison.json", witness)
            write_json(args.output/"witness-comparison.json", witness)
        archive_mode(args,mode,"complete")
    write_json(args.output/"status.json",dict(stage="complete",gpu_uuid=pinned,
        operator_witness_finite=witness["finite_and_comparable"],gpu_holders_started=0))


if __name__ == "__main__":
    main()
