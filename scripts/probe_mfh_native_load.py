"""Finite second-card native model/graph setup qualification; no speed sample."""
import argparse
from datetime import datetime, timezone
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

GPU = "GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d"
PYTHON = "/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python"
POLICY = Path("/root/gs/cluster-policy.json")


def bound_writers(root):
    """Write only this explicitly owned diagnostic root, outside helper checkout."""
    from bench.recurrent.cell_checkpoint import _payload_digest
    root = root.resolve()

    def write(path, payload):
        path = Path(path)
        if not path.resolve().is_relative_to(root):
            raise ValueError("Probe output escapes its owned root")
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode()
        if path.suffix == ".gz":
            raw = gzip.compress(raw, mtime=0)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)

    def seal(path, payload):
        write(path, dict(payload, payload_sha256=_payload_digest(payload)))

    return write, seal


def live(pid):
    if not isinstance(pid, int):
        return False
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().split(") ", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def worker(args):
    sys.path.insert(0, str(args.native_checkout))
    from bench.common import digest
    from bench.recurrent.mfh_native import huginn_profile, profile_record, source_identity
    from scripts.run_mfh_native_qualifier import input_binding, load_native_runner
    args.upstream = args.native_checkout / "third_party/loopahead"
    args.assets = Path("/root/gs/LoopSpec_runtime")
    args.cohort = args.assets / "data/loopspec_bench/cohort.json"
    args.gpu_uuid = GPU
    write_json, seal = bound_writers(args.root)
    out = args.root / "repo/results/native-load/slot-00"
    phase = "source_identity"

    def progress(stage):
        nonlocal phase
        phase = stage
        write_json(out / "progress.json", dict(stage=stage, pid=os.getpid()))
        print("Native load-only qualification: " + stage, flush=True)

    try:
        source = source_identity(args.upstream)
        profile = huginn_profile(paper=True, root=args.upstream)
        if any(k.startswith("LOOPAHEAD_") for k in os.environ):
            raise ValueError("Require a clean native-profile environment")
        profile.apply_environment()
        os.environ["LOOPAHEAD_RAVEN_POSITION_SEED"] = "20261125"
        binding, _, _, _ = input_binding(args, profile, source)
        seal(out / "input-binding.json.gz", binding)
        progress("device_identity")
        import torch
        if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") != GPU.removeprefix("GPU-"):
            raise ValueError("Pin the leased temporary GPU6")
        progress("native_model_and_graph_load")
        initializers = []
        runner = load_native_runner(args, profile, initializers)
        torch.cuda.synchronize()
        graph = runner.decode_cuda_graph_runner
        if graph is None or runner.recurrent_stages != 32 or len(initializers) != 1:
            raise ValueError("Require original native graphs, T32 and one common initializer")
        if not type(graph).__module__.startswith("loopahead."):
            raise ValueError("A different CUDA Graph implementation shadowed the original")
        pre = runner.model.pre_executor
        bank = pre.initial_hidden_by_position.detach().contiguous().view(torch.uint8).cpu()
        result = dict(kind="mfh-native-model-graph-load-qualification-v1", status="load_ready",
            source=source, profile=profile_record(profile, paper=True),
            input_binding_sha256=digest(binding), gpu_uuid=GPU, target_depth=runner.recurrent_stages,
            native_graph_class=type(graph).__module__ + "." + type(graph).__name__,
            initializers=initializers, initial_state_bank_sha256=sha256(bank.numpy().tobytes()).hexdigest(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            generated_requests=0, timed_executions=0, speed_point=False,
            formal_gpu7_queue_unchanged=True)
        seal(out / "result.json.gz", result)
        progress("complete")
        print(json.dumps({k: result[k] for k in ("status", "native_graph_class", "timed_executions")}), flush=True)
        return 0
    except BaseException as error:
        write_json(out / "failure.json", dict(stage=phase, error_type=type(error).__name__,
            error=str(error), traceback=traceback.format_exc(), speed_point=False))
        raise


def parent(args):
    sys.path.insert(0, str(args.native_checkout))
    from bench.common import digest, read_json
    from scripts.archive_forest_groups import atomic_json, scan
    from scripts.run_shared_a800_cell import stage_failure
    root = args.root
    _, seal = bound_writers(root)
    launch = read_json(root / "launch.json")
    if datetime.now(timezone.utc) >= datetime.fromisoformat("2026-12-06T14:35:04+08:00"):
        raise ValueError("Expiration reached before finite graph setup")
    if (root / "worker-attempt.json").exists():
        raise ValueError("Preserve the one existing setup attempt")
    out = root / "repo/results/native-load"
    binding = dict(kind="native-load-only-outer-binding", code_commit=launch["code_commit"],
        helper_source_commit=launch["helper_source_commit"], gpu_uuid=GPU,
        frozen_plan_sha256=launch["frozen_plan_sha256"], timed_executions=0,
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if binding["script_sha256"] != launch["script_sha256"]:
        raise ValueError("Transferred probe source differs")
    seal(out / "binding.json", binding)
    seal(out / "slot-00/source-snapshot.json.gz", dict(source=Path(__file__).read_text()))
    log = root / "native-load.log"
    try:
        with Path("/root/gs/forest-policy.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = read_json(POLICY)
            if (policy["max_resident_gpus"] != 1 or policy["max_concurrent_gpus"] != 2
                    or policy["temporary_gpu_index"] != 6 or GPU not in policy["allowed_gpu_uuids"]):
                raise ValueError("Temporary GPU policy differs")
            if any(live(policy.get(k)) for k in ("temporary_pid", "temporary_work_pid")):
                raise ValueError("Another temporary task is live")
            apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                             "--format=csv,noheader"], text=True)
            if any(line.split(",")[0].strip() == GPU for line in apps.splitlines()):
                raise ValueError("Temporary GPU has an existing process")
            policy.update(temporary_work_pid=os.getpid(),
                          temporary_purpose="Finite native MFH model/graph load qualification; no speed sample")
            atomic_json(POLICY, policy)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="6", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat", XDG_CACHE_HOME="/root/gs/LoopSpec_runtime/cache",
            PATH="/root/gs/LoopSpec_runtime/.venvs/loopspec/bin:/usr/local/cuda/bin:" + os.environ["PATH"],
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        for key in list(env):
            if key.startswith("LOOPAHEAD_"):
                del env[key]
        command = [PYTHON, "-u", str(Path(__file__)), "--worker", "--root", str(root),
                   "--native-checkout", str(args.native_checkout)]
        with log.open("xb") as stream:
            child = subprocess.Popen(command, cwd=args.native_checkout, env=env,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            atomic_json(root / "worker-attempt.json", dict(pid=child.pid, command=command,
                        timings=0, started=datetime.now(timezone.utc).isoformat()))
            atomic_json(root / "status.json", dict(stage="actual_gpu_setup", pid=os.getpid(),
                        worker_pid=child.pid, timed_executions=0))
            rc = child.wait()
        failure = stage_failure(log, 0, rc) if rc else None
        seal(out / "slot-00/raw-log.json.gz", dict(raw_log=log.read_text(), returncode=rc, failure=failure))
        terminal = dict(kind="native-load-terminal-not-a-speed-group", returncode=rc, failure=failure,
                        gpu_uuid=GPU, timed_executions=0, graph_setup_only=True)
        seal(out / "slot-00/complete.json.gz", dict(binding_sha256=digest(binding), row=terminal))
        atomic_json(root / "status.json", dict(stage="complete" if rc == 0 else "complete_with_failures",
            pid=os.getpid(), completed_groups=1, terminal=terminal))
        scan(root)
        print(json.dumps(terminal), flush=True)
        return rc
    except BaseException:
        raw = traceback.format_exc()
        (root / "controller-failure.txt").write_text(raw)
        atomic_json(root / "status.json", dict(stage="failed", pid=os.getpid(), raw_failure=raw))
        raise
    finally:
        with Path("/root/gs/forest-policy.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = read_json(POLICY)
            if policy.get("temporary_work_pid") == os.getpid():
                policy["temporary_work_pid"] = None
                atomic_json(POLICY, policy)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--native-checkout", type=Path, required=True)
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    return worker(args) if args.worker else parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
