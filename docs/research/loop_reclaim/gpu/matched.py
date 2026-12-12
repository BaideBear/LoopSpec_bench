"""Equal-work validation. Three queued one-token prompts plus 18 fixed-length streams.

All paths use the same real LoopMax model, drafter and compacting native tail.
This is a closed, round-triggered panel. It does not proxy an open arrival process.
"""

import argparse
import os
import hashlib
import json
import random
from pathlib import Path
from statistics import median
import time

import torch
from harness import ROOT, allocate, prefill, launch
from pair import panel, encode
from pipeline import Pipeline, frontier


def fingerprint(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


class Work:
    def __init__(self, cache, args):
        self.cache = cache
        self.rt = rt = cache.runtime
        self.n = n = args.active
        self.p = p = args.prompt
        self.limit = args.tokens
        self.calls = args.prompts
        a, self.b, self.sig = panel(rt, n, p, args.offset)
        self.lengths = [t.numel() for t in a]
        self.rows = rows = allocate(rt, [k + self.limit + 16 for k in self.lengths] + [p + 16])
        self.anchor = torch.cat(
            [prefill(rt, rows[j : j + min(n - j, 4)], a[j : j + 4]) for j in range(0, n, 4)]
        )
        self.initial = rt._tensor(self.lengths, torch.int32)
        self.jobs = [self.b] + [
            panel(rt, n, p, args.offset + j * 7)[1] for j in range(1, self.calls)
        ]
        self.job_signatures = [fingerprint(b.tolist()) for b in self.jobs]
        self.ref_b = [prefill(rt, rows[-1:], [b]).item() for b in self.jobs]
        self.pipe = Pipeline(self)

    def tail(self, ledger):
        # Dynamic removal of finished requests. No assumption that truncated
        # speculation is free: continue until the final request actually finishes.
        rt, n = self.rt, self.n
        while True:
            active = [i for i in range(n) if len(ledger[i]) < self.limit]
            if not active:
                return
            size = self.cache._size(len(active))
            entry = self.cache._entry(size, 0, 8)
            assert entry is not None
            pad = size - len(active)
            length = [self.lengths[i] + len(ledger[i]) for i in active]
            entry.visible.copy_(rt._tensor(length + [0] * pad, torch.int32))
            entry.rows.copy_(rt._tensor([self.rows[i] for i in active] + [0] * pad))
            entry.anchors.copy_(rt._tensor([ledger[i][-1] for i in active] + [0] * pad))
            entry.limit.copy_(
                rt._tensor(
                    [min(16, self.limit - len(ledger[i])) for i in active] + [16] * pad, torch.int32
                )
            )
            entry.front.replay()
            graph, out = entry.finishes[0]
            graph.replay()
            for i, seq in zip(active, encode(out, len(active))):
                assert 1 <= len(seq) <= self.limit - len(ledger[i])
                ledger[i].extend(seq)
            yield len(active)

    def serve(self, policy, first, margin):
        p, n, u = self.p, self.n, self.pipe
        gate = margin >= 0
        u.prefix.copy_(self.initial)
        u.anchors.copy_(self.anchor)
        u.margin.fill_(margin)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * self.calls + 1)]
        decisions = []
        buf = []
        answers = []
        torch.cuda.synchronize()
        begin = time.perf_counter()
        events[0].record()
        for ix, b in enumerate(self.jobs):
            progress = 0
            u.ids[n * 16 :].copy_(b)
            for j, (start, stop) in enumerate(((0, first), (first, p))):
                u.front(start, stop, gate)[0].replay()
                rows = int(u.count) if gate else n * 16
                count = min(n * 16, ((rows + 31) // 32) * 32)
                end = p if j else frontier(policy, n, p, count, first)
                assert progress < end <= stop
                u.offset.fill_(progress)
                new = (count, end - progress) not in u.deeps
                graph, out, s = u.deep(count, end - progress)
                if new:
                    w = s.widths[:n].tolist()
                    assert sum(w) == count and min(w) >= 1 and max(w) <= 16
                graph.replay()
                saved = tuple(t.clone() for t in out)
                u.anchors.copy_(saved[2])
                u.prefix.copy_(saved[3])
                decisions.append((rows, count, end - progress))
                progress = end
                buf.append(saved)
                events[2 * ix + j + 1].record()
            answers.append(saved[4])
        events[-1].synchronize()
        gaps = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        ledger = [[] for _ in range(n)]
        commits = []
        for out in buf:
            chunks = encode(out, n)
            commits.append(sum(map(len, chunks)))
            for trace, chunk in zip(ledger, chunks):
                trace.extend(chunk)
        b_tokens = [t.item() for t in answers]
        assert all(0 < len(t) <= self.limit for t in ledger)
        tail = list(self.tail(ledger))
        torch.cuda.synchronize()
        elapsed = 1000 * (time.perf_counter() - begin)
        assert all(len(t) == self.limit for t in ledger)
        return (
            dict(total_ms=elapsed, steps_ms=gaps),
            dict(
                decisions=decisions,
                commits=commits,
                tail=tail,
                output_sha256=fingerprint([ledger, b_tokens]),
                all_prompts_match=b_tokens == self.ref_b,
            ),
            ledger,
        )

    def verify(self, ledger):
        # Independently score the entire produced continuation with full-depth
        # teacher forcing, not with the shallow heuristic or the drafter.
        from loopmax.sglang.runtime.packed import Stage

        rt = self.rt
        result = []
        for i in range(0, self.n, 4):
            part = ledger[i : i + 4]
            k = len(part)
            s = Stage(rt, [self.limit] * k)
            s.rows.copy_(rt._tensor(self.rows[i : i + k]))
            s.prefix.copy_(self.initial[i : i + k])
            expected = rt._tensor(part)
            ids = s.batch.input_ids.view(k, self.limit)
            ids[:, 0].copy_(self.anchor[i : i + k])
            ids[:, 1:].copy_(expected[:, :-1])
            s.bind()
            with s.active():
                h, _ = rt.forward_stage(s.batch, None, False)
                _, pred = rt.forward_stage(s.batch, h, True)
            result.extend(
                [(i + a, b) for a, b in (pred.view_as(expected) != expected).nonzero().tolist()]
            )
        return result


def run(cache, args):
    w = Work(cache, args)
    plans = {
        "full": ("align", 160, -1),
        "balanced": ("align", 160, 2),
        "fixed128": ("align", 128, 2),
        "adaptive": ("move", 160, 2),
    }
    results = {}
    seen = {}
    for name, plan in plans.items():
        _, diag, ledger = w.serve(*plan)
        key = diag["output_sha256"]
        if key not in seen:
            seen[key] = w.verify(ledger)
        results[name] = dict(
            plan=plan, diagnostics=diag, target_disagreements=seen[key], samples=[]
        )
        print(
            "CHECK",
            name,
            key[:10],
            len(seen[key]),
            diag["all_prompts_match"],
            diag["commits"],
            diag["tail"],
            flush=True,
        )

    def graphs():
        return [len(w.pipe.fronts), len(w.pipe.deeps), len(cache.graphs)]

    fixed = graphs()
    rng = random.Random(393)
    order = list(plans)
    for rep in range(args.pairs):
        rng.shuffle(order)
        for name in order:
            sample, diag, _ = w.serve(*plans[name])
            assert diag == results[name]["diagnostics"], name
            assert fixed == graphs(), "timed path captured a graph"
            results[name]["samples"].append(sample)
        print("REPEAT", rep + 1, flush=True)
    for name, r in results.items():
        print(
            "EQUAL",
            name,
            *[
                round(median(fn(x) for x in r["samples"]), 2)
                for fn in [
                    lambda x: x["total_ms"],
                    lambda x: sum(x["steps_ms"]),
                    lambda x: max(x["steps_ms"]),
                ]
            ]
        )
    payload = dict(
        deterministic=os.getenv("RECLAIM_DETERMINISTIC") == "1",
        config=vars(args),
        panel_sha256=w.sig,
        contexts=w.lengths,
        prompts_sha256=w.job_signatures,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        graphs=fixed,
        peak_allocated=torch.cuda.max_memory_allocated(),
        results=results,
    )
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--active", type=int, default=18)
    parser.add_argument("--prompt", type=int, default=327)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--prompts", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assert 2 <= args.active <= 32 and args.prompt > 160 and 0 < 32 * args.prompts <= args.tokens
    launch(lambda cache: run(cache, args))
