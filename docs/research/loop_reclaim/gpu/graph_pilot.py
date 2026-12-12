"""Paired GPU graph timing. Fixed inputs, repeated replays, no server or client timing."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
import torch

from harness import launch, allocate, prefill, timed


def run(cache, args):
    from loopmax.sglang.runtime.rounds import slab_layout

    rt = cache.runtime
    n, p, ctx = args.active, args.prompt, args.context
    rows = allocate(rt, [ctx + 16] * n + [p])
    g = torch.Generator(device=rt.device).manual_seed(args.seed)
    a = torch.randint(128, 30000, (n, ctx), generator=g, device=rt.device)
    b = torch.randint(128, 30000, (p,), generator=g, device=rt.device)
    anchor = torch.cat(
        [prefill(rt, rows[i : i + min(4, n - i)], list(a[i : i + 4])) for i in range(0, n, 4)]
    )
    expected = prefill(rt, [rows[-1]], [b]).item()
    print("PREFILL", n, p, ctx, flush=True)

    def build(size, x):
        # A negative x means decode alone. A positive x credits an already
        # cached full-depth B prefix. No benefit is charged for computing it.
        slab = 0
        if x >= 0:
            slab, ids, r, w = slab_layout(
                rt, cache.slabs, 6, b[x:], rt._tensor([rows[-1]]), [p - x]
            )
        entry = cache._entry(size, slab, 8)
        pad = size - n
        entry.load(
            torch.nn.functional.pad(anchor, (0, pad)),
            rt._tensor(rows[:n] + [0] * pad),
            rt._tensor([ctx] * n + [0] * pad, torch.int32),
            entry.eos,
            entry.limit,
            entry.room,
        )
        if slab:
            entry.slab.load(ids, r, w)
            entry.first.prefix[size].fill_(x)

        def replay():
            entry.front.replay()
            graph, out = entry.finishes[0]
            graph.replay()
            return out

        return replay, slab

    variants = {"stock": (32, 0), "tight": (n, 0), "decode": (n, -1)}
    # A single graph cache can serve several widths, so reload all of its
    # input buffers for each case outside the measured interval.
    for x in args.advance:
        variants[f"credit{x}"] = (n, x)

    def signature(out):
        lens = out[1][:n].tolist()
        tokens = [row[:k] for row, k in zip(out[0][:n].tolist(), lens)]
        return dict(ids=tokens, lengths=lens, first=out[5][0].item() if len(out) > 5 else None)

    sigs, shapes = {}, {}
    for label, (size, x) in variants.items():
        fn, slab = build(size, x)
        sigs[label] = signature(fn())
        shapes[label] = [size, slab]
        print("SHAPE", label, size, slab, sigs[label]["first"] == expected, flush=True)
    raw = []
    rng = random.Random(args.seed)
    for i in range(args.pairs):
        order = list(variants)
        rng.shuffle(order)
        values = {}
        for label in order:
            fn, _ = build(*variants[label])
            ms, out = timed(fn)
            assert signature(out) == sigs[label], (i, label)
            values[label] = ms
        raw.append(values)
    checks = {
        k: {
            "same_A": v["ids"] == sigs["stock"]["ids"],
            "same_B": v["first"] == expected if k != "decode" else None,
        }
        for k, v in sigs.items()
    }
    print("MEDIAN", {k: round(median(r[k] for r in raw), 3) for k in variants}, flush=True)
    print("CHECKS", checks, flush=True)
    payload = dict(
        config=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        shapes=shapes,
        checks=checks,
        ms=raw,
        baseline_committed=sum(sigs["stock"]["lengths"]),
    )
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--active", type=int, default=18)
    parser.add_argument("--context", type=int, default=384)
    parser.add_argument("--prompt", type=int, default=327)
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--advance", type=int, nargs="+", default=[8, 16, 32, 80])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assert 0 < args.active <= 32 and all(0 < x < args.prompt for x in args.advance)
    launch(lambda cache: run(cache, args))
