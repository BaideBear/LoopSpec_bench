"""Capture one short, explicitly non-timing Forest/strong-control GPU trace."""
import argparse
from contextlib import contextmanager
from fcntl import flock, LOCK_EX, LOCK_NB
from functools import wraps
import os
from pathlib import Path
import subprocess
import sys

from bench.common import read_json, write_json
from bench.recurrent.matrix import sha256_file
from scripts import probe_forest
from scripts.run_shared_a800_cell import GPU_LOCK_ROOT, lease_idle_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-arm", choices=tuple(probe_forest.ARMS), required=True)
    parser.add_argument("--capture-start", type=int, default=16)
    parser.add_argument("--capture-steps", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=(4, 5, 6, 7), required=True)
    parser.add_argument("--profile-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--guard", nargs=4, help=argparse.SUPPRESS)
    args, rest = parser.parse_known_args()
    if args.profile_arm in (probe_forest.BULK_QUIET_ARMS.keys() | probe_forest.ATOMIC_CYCLE_ARMS.keys()):
        parser.error('Bulk quiet profiling needs a per-core capture hook; advance-only tracing is insufficient')
    if args.capture_start < 0 or args.capture_steps < 1 or "--arms" in rest:
        parser.error("Use a nonempty capture window and exactly one --profile-arm")
    if args.output.exists():
        parser.error("Choose a new profile output path")
    if not args.profile_child:
        if args.guard:
            parser.error("The GPU guard is only supplied by the profiling parent")
        # Acquire the idle GPU *before* Nsight injects CUDA into the child.
        # The ordinary probe's idle test would otherwise see profiler-owned
        # allocations. Keep the same physical GPU flock for the whole child.
        # Utilization counters can remain nonzero briefly after the preceding
        # real worker exits. Recheck instead of failing the diagnostic queue.
        with lease_idle_gpu(args.gpu, wait_seconds=60) as (gpu, fd):
            command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                       "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--output",
                       str(args.output.parent / args.profile_arm), sys.executable, "-u", "-m",
                       "scripts.profile_forest", *sys.argv[1:], "--profile-child", "--guard",
                       str(os.getpid()), str(fd), str(os.fstat(fd).st_ino), gpu]
            rc = subprocess.run(command, env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu, "DISPLAY": ""}).returncode
        raise SystemExit(rc)
    if not args.guard:
        parser.error("A profiling child requires its live parent's GPU lease")
    parent, fd, inode, gpu = args.guard
    lock = GPU_LOCK_ROOT / f".loopspec-cell-{gpu}.lock"

    @contextmanager
    def inherited_lease(index, **kwargs):
        guard = Path(f"/proc/{int(parent)}/fd/{int(fd)}")
        if (index != args.gpu or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu
                or not guard.exists() or guard.resolve() != lock.resolve()
                or guard.stat().st_ino != int(inode)):
            raise ValueError("Profiling parent lost the exact GPU lease")
        with lock.open("a") as stream:
            try:
                flock(stream, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                yield gpu, None
            else:
                raise ValueError("Profiling parent's GPU lock is not held")

    original_lease = probe_forest.lease_idle_gpu
    probe_forest.lease_idle_gpu = inherited_lease
    import torch

    measure = probe_forest.measure_fixed_arm
    captured = []

    def instrumented(runtime, requests, targets, arm, *positional, **options):
        selected = arm == "ar" if args.profile_arm == "ar" else arm != "ar"
        if not selected:
            return measure(runtime, requests, targets, arm, *positional, **options)
        executor, bridge = runtime.executor, runtime.executor.bridge
        replacements = []
        step = 0
        active = False

        def wrap(obj, name, label):
            original = getattr(obj, name)
            @wraps(original)
            def traced(*a, **kw):
                if active:
                    with torch.cuda.nvtx.range(label):
                        return original(*a, **kw)
                return original(*a, **kw)
            replacements.append((obj, name, original))
            setattr(obj, name, traced)

        for obj, name, label in (
            (executor, "_decode_routes", "routes"),
            (executor, "_readout_selected", "readout_select"),
            (bridge, "_stage", "decode_metadata"),
            (bridge, "_stage_extend", "extend_metadata"),
            (bridge, "_core", "recurrent_model"),
            (bridge, "readout", "readout_model"),
            (bridge, "coda", "coda_model"),
            (bridge, "prelude", "prelude_model"),
        ):
            wrap(obj, name, label)
        from bench.recurrent.forest import ForestController
        from bench.recurrent.policies import GreedyPipeline
        from bench.recurrent.loopcache import LoopCacheDynamic
        from bench.recurrent.shadowcache import ShadowCacheController, ShadowChain
        wrap(ForestController, "plan", "forest_plan")
        wrap(GreedyPipeline, "plan", "policy_plan")
        wrap(LoopCacheDynamic, "plan", "loopcache_plan")
        wrap(LoopCacheDynamic, "step", "loopcache_step")
        wrap(ShadowChain, "step", "shadow_step")
        wrap(ShadowCacheController, "prepare", "shadow_prepare")
        wrap(ShadowCacheController, "plan", "shadow_plan")
        original_advance = executor.advance

        def advance(batch):
            nonlocal step, active
            if step == args.capture_start:
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                active = True
            if active:
                captured.append(dict(step=step, cells=len(batch),
                                     readout_rows=sum(l.readout is not None for l in batch),
                                     topk_rows=sum(l.readout == "draft" and l.topk > 0 for l in batch),
                                     request_loop_rows=len({(l.key[0], l.loop) for l in batch})))
                with torch.cuda.nvtx.range("core_pass"):
                    result = original_advance(batch)
            else:
                result = original_advance(batch)
            step += 1
            if active and step == args.capture_start + args.capture_steps:
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
                active = False
            return result

        executor.advance = advance
        try:
            return measure(runtime, requests, targets, arm, *positional, **options)
        finally:
            if active:
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
            executor.advance = original_advance
            for obj, name, original in reversed(replacements):
                setattr(obj, name, original)

    probe_forest.measure_fixed_arm = instrumented
    argv = sys.argv
    arms = ["ar"] if args.profile_arm == "ar" else ["ar", args.profile_arm]
    sys.argv = [argv[0], *rest, "--gpu", str(args.gpu), "--output", str(args.output), "--arms", *arms]
    try:
        probe_forest.main()
    finally:
        sys.argv = argv
        probe_forest.lease_idle_gpu = original_lease
        probe_forest.measure_fixed_arm = measure
        if args.output.exists():
            receipt = read_json(args.output)
            receipt.update(kind="forest-development-profile-v1", role="diagnostic_trace_not_timing",
                           profile=dict(arm=args.profile_arm, first_step=args.capture_start,
                                        requested_steps=args.capture_steps, captured=captured))
            receipt["sources"]["scripts/profile_forest.py"] = sha256_file(Path(__file__))
            for arm in receipt["arms"].values():
                arm["speedup"] = arm["tokens_per_second"] = None
            write_json(args.output, receipt)
    if len(captured) != args.capture_steps:
        raise ValueError("Target generation did not cover the requested profile window")


if __name__ == "__main__":
    main()
