"""Standalone LoopMax 4b63e10 + SGLang 0.5.23 scheduler, single device, no HTTP service."""

import hashlib
import os
from pathlib import Path
import torch

ROOT = Path(os.environ["LOOP_ROOT"])
MODEL = ROOT / "runtime/models/Huginn-3.5B"


def worker(*, capacity=64):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.server_args import prepare_server_args, PortArgs
    from sglang.srt.runtime_context import publish, SpawnRanks
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.managers.scheduler import Scheduler
    from loopmax.sglang.runtime import rounds

    sha = hashlib.sha256(Path(rounds.__file__).read_bytes()).hexdigest()
    assert sha == "c2d5fbc6ae83d832858a79dcab71561efbd6a57ce46b5c4016600b4a80126fe5"
    assert torch.cuda.device_count() == 1 and os.environ.get("LOOPMAX_BLOCKS") == "1"
    args = prepare_server_args(
        [
            "--model-path",
            str(MODEL),
            "--attention-backend",
            "fa3",
            "--dtype",
            "bfloat16",
            "--page-size",
            "1",
            "--max-running-requests",
            str(capacity),
            "--context-length",
            "4096",
            "--disable-radix-cache",
            "--mem-fraction-static",
            "0.60",
            "--speculative-algorithm",
            "LOOPMAX",
            "--speculative-draft-model-path",
            str(ROOT / "models/LoopMax-Huginn"),
            "--random-seed",
            "42",
            *(
                ["--enable-deterministic-inference"]
                if os.getenv("RECLAIM_DETERMINISTIC") == "1"
                else []
            ),
        ]
    )
    args.resolve_once()
    _set_envs_and_config(args)
    args.check_server_args()
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    ports = PortArgs.init_new(args)
    # Capture only the shapes we measure. Never enter the scheduler event loop.
    from unittest.mock import patch

    with patch.object(rounds.RoundCache, "prewarm", lambda self: None):
        scheduler = Scheduler(args, ports)
    return scheduler


def launch(fn):
    try:
        scheduler = worker()
        print("READY", torch.cuda.get_device_name(), torch.__version__, flush=True)
        with torch.inference_mode():
            fn(scheduler.draft_worker.rounds)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def allocate(rt, widths):
    runner = rt.target.runner
    pool = runner.req_to_token_pool
    rows = pool.alloc_rows(len(widths))
    slots = runner.token_to_kv_pool_allocator.alloc(sum(widths))
    assert slots is not None and rows and min(rows) > 0
    for i, row in enumerate(rows):
        start = sum(widths[:i])
        pool.write((row, slice(0, widths[i])), slots[start : start + widths[i]].int())
    return rows


def prefill(rt, rows, tokens):
    from loopmax.sglang.runtime.packed import Stage

    widths = [t.numel() for t in tokens]
    s = Stage(rt, widths)
    s.rows.copy_(rt._tensor(rows))
    s.batch.input_ids.copy_(torch.cat(tokens))
    s.bind()
    last = s.meta.cu_seqlens_q[1:].long() - 1
    with s.active():
        state, _ = rt.forward_stage(s.batch, None, False)
        final, _ = rt.forward_stage(s.batch, state, False)
        return rt.project_rows(s.batch, s.batch.input_ids[last], final[last])


def timed(fn):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    out = fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), out
