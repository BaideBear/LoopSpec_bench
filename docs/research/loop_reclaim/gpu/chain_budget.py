"""Give K requests a second block without enlarging the final verification.

Only the first R8-matched prefix survives on selected lanes. Replace the
original speculative suffix with a new block anchored by R8's correction.
The whole path is verified as a single contiguous sequence by R32. Rejection
may cost progress versus retaining both branches. No R8 prediction is trusted.
"""

import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import time

import torch

from boundary import panel
from harness import allocate, prefill, launch
from matched import Work, fingerprint
from pair import encode


def spliced(cache, first, k, budget, pool, *, confidence=False):
    from loopmax.sglang.runtime.packed import Stage, verify_packed
    from loopmax.sglang.runtime.rounds import capture

    rt = cache.runtime
    n = first.size
    assert 0 < k <= n and n < budget <= 16 * n
    extra = Stage(rt, [16] * k)
    q, r = divmod(budget, n)
    deep = Stage(rt, [q + int(i < r) for i in range(n)], max_width=32)
    pos = torch.arange(1, 32, device=rt.device)[None, :]
    idx = torch.arange(budget, device=rt.device)
    rank = torch.arange(k, device=rt.device)
    all_lanes = torch.arange(n, device=rt.device)
    first_ids, h1 = first.state

    def body():
        m = first.match[0]
        # Caller requires at least K live lanes eligible for a second block.
        if confidence:
            stop = all_lanes * 16 + m.long()
            with first.first.active():
                logits = rt.logits(first.first.batch, first_ids[stop], h1[stop]).float()
                value = logits.softmax(-1).amax(-1)
        else:
            value = m
        score = torch.where(first.room >= 2, value, -1)
        selected = score.topk(k).indices
        a = first.anchor[0].index_select(0, selected)
        original = first.visible.index_select(0, selected)
        cut = m + 1
        extra.prefix.copy_(original + cut.index_select(0, selected))
        extra.rows.copy_(first.rows.index_select(0, selected))
        extra.bind()
        with extra.active():
            candidates = rt.drafter.propose_blocks(a, extra.pages, extra.prefix, original)
            block = extra.batch.input_ids.view(k, 16)
            block[:, 0].copy_(a)
            block[:, 1:].copy_(candidates)
            h2, shallow = rt.forward_stage(extra.batch, None, True)
            correct = shallow.view(k, 16)[:, :15] == candidates
            m2 = correct.int().cumprod(1).sum(1, dtype=torch.int32)
        # Flatten one variable-length chain per lane. Its page layout is
        # contiguous because extra overwrote the uncommitted R8 suffix in place.
        owner = torch.full_like(all_lanes, -1).scatter_(0, selected, rank)
        extended = owner >= 0
        avail = torch.where(extended, cut + 16, 16)
        expected = cut.scatter_add(0, selected, m2 + 1)
        # Each optional row advances the prefix. Favor matched draft tokens,
        # discount all positions beyond the predicted branch point.
        cost = (
            pos
            + 32 * (pos >= expected[:, None]).long()
            + 4 * (extended[:, None] & (pos >= cut[:, None])).long()
        )
        cost = cost + 512 * (pos >= first.limit[:, None]).long() * (first.room[:, None] < 2).long()
        cost = cost + 1024 * (first.rows[:, None] == 0).long()
        cost = cost.masked_fill(pos >= avail[:, None], 100000)
        chosen = cost.flatten().topk(budget - n, largest=False, sorted=False).indices
        kept = torch.zeros_like(cost.flatten(), dtype=torch.int32).scatter_(0, chosen, 1)
        sizes = kept.view(n, 31).sum(1, dtype=torch.int32) + 1
        deep.widths.copy_(sizes)
        deep.set_widths()
        deep.prefix.copy_(first.visible)
        deep.rows.copy_(first.rows)
        deep.bind()
        lane = torch.searchsorted(deep.cu[1:n], idx.int(), right=True)
        col = idx - deep.cu[lane]
        branch = extended[lane] & (col >= cut[lane])
        source = torch.where(branch, (n + owner[lane]) * 16 + col - cut[lane], lane * 16 + col)
        ids = deep.batch.input_ids
        ids.copy_(torch.cat((first_ids, extra.batch.input_ids)).index_select(0, source))
        carried = torch.cat((h1, h2)).index_select(0, source)
        with deep.active():
            _, pred = rt.forward_stage(deep.batch, carried, True)
            # The physical size can exceed a request's last output limit.
            limits = torch.where(extended, sizes, torch.minimum(sizes, first.limit))
            out = verify_packed(
                ids, pred, deep.cu[:n], limits, None, first.anchors, first.visible, 32
            )
        return (*out, sizes, selected, cut.clone(), m2, *((score,) if confidence else ()))

    graph, results = capture(rt, body, pool)
    return graph, results, body


class Chains(Work):
    def __init__(self, cache, args, *, queue=None):
        from loopmax.sglang.runtime.rounds import RoundCache

        self.rt = rt = cache.runtime
        self.single = cache
        self.double = RoundCache(rt)
        self.double.depth = 2
        assert self.single.depth == 1
        self.n = n = args.batch
        self.limit = args.tokens
        if queue is not None:
            seqs = queue[:n]
        else:
            groups = panel(args)
            assert len(groups) == len(args.datasets.split(",")) and n % len(groups) == 0
            # Alternate owners while keeping the same per-dataset index order.
            seqs = [groups[i % len(groups)][2][i // len(groups)] for i in range(n)]
        self.sig = fingerprint(seqs)
        self.lengths = list(map(len, seqs))
        sizes = [k + self.limit + 32 for k in self.lengths]
        if queue is not None:
            # Every physical slot may host any subsequent request.
            sizes = [max(map(len, queue)) + self.limit + 32] * n
        assert sum(sizes) <= 15200 and max(sizes) <= 4096
        self.rows = rows = allocate(rt, sizes)
        a = [rt._tensor(q) for q in seqs]
        self.initial = rt._tensor(self.lengths, torch.int32)
        self.anchor = torch.cat(
            [prefill(rt, rows[j : j + 4], a[j : j + 4]) for j in range(0, n, 4)]
        )
        self.pool = torch.cuda.graph_pool_handle()
        self.branches = {}
        self.compact = {}
        self.args = args
        first = self.double._entry(n, 0, 8)
        first.rows.copy_(rt._tensor(rows))
        first.anchors.copy_(self.anchor)
        first.visible.copy_(self.initial)
        first.room.fill_(2)
        first.front.replay()
        for method in args.methods.split(","):
            if method.startswith("draft-") or (
                queue is not None and method.startswith(("flat-", "defer-"))
            ):
                # Use the same draft-confidence implementation as the two-budget
                # experiment. Bind its inputs to the live, compacted request list.
                from types import SimpleNamespace
                from decode_budget import Budget

                single = self.single._entry(n, 0, 8)
                desc = SimpleNamespace(
                    rt=rt,
                    n=n,
                    rows=rows,
                    initial=self.initial,
                    anchor=self.anchor,
                    pool=self.pool,
                    graphs=self.compact,
                    sustain=True,
                    visible=single.visible,
                    anchors=single.anchors,
                    remaining=single.limit,
                )
                single.rows.copy_(first.rows)
                Budget.capture(desc, method, live_rows=single.rows)
            if method.startswith(("splice", "surplus")):
                _, k, b = method.split("-")
                self.branches[method] = spliced(self.double, first, int(k), int(b), self.pool)

    def run_one(self, method, warm):
        rt = self.rt
        ledger = [[] for _ in range(self.n)]
        emissions = []
        anchors = self.anchor.tolist()
        alias = []
        stamps = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        while True:
            active = [i for i, row in enumerate(ledger) if len(row) < self.limit]
            count = len(active)
            if count == 0:
                break
            size = self.single._size(count)
            eligible = method in self.branches and size == self.n
            use_two = method == "two" or eligible or (method != "one" and count <= self.args.switch)
            cache = self.double if use_two else self.single
            if not warm:
                assert (size, 0, 8) in cache.graphs
            entry = cache._entry(size, 0, 8)
            pad = size - count
            remaining = [self.limit - len(ledger[i]) for i in active]
            entry.rows.copy_(rt._tensor([self.rows[i] for i in active] + [0] * pad))
            entry.visible.copy_(
                rt._tensor(
                    [self.lengths[i] + len(ledger[i]) for i in active] + [0] * pad, torch.int32
                )
            )
            entry.anchors.copy_(
                rt._tensor([ledger[i][-1] if ledger[i] else anchors[i] for i in active] + [0] * pad)
            )
            entry.limit.copy_(rt._tensor([min(16, r) for r in remaining] + [16] * pad, torch.int32))
            entry.room.copy_(
                rt._tensor(
                    [1 + int(r >= 32 and use_two) for r in remaining] + [1] * pad, torch.int32
                )
            )
            use_compact = method in self.compact and size == self.n
            if not use_compact:
                entry.front.replay()
            gated = int(entry.gated[0]) if use_two and max(remaining) >= 32 else 0
            kind = "one"
            detail = None
            preview = None
            take = eligible and gated >= int(method.split("-")[1])
            if eligible and method.startswith("surplus"):
                preview = entry.match[0, :count].tolist()
                _, k, b = method.split("-")
                k, b = int(k), int(b)
                early = sum(m >= 14 and r >= 32 for m, r in zip(preview, remaining))
                base = pad + sum(min(16, m + 3, r) for m, r in zip(preview, remaining))
                take = take and early * 3 >= k * 2 and base + 6 * k <= b
            if use_compact:
                kind = "draft"
                graph, out, _ = self.compact[method]
                graph.replay()
                detail = [out[4].clone(), out[5].clone()]
            elif take:
                kind = "splice"
                graph, out, _ = self.branches[method]
                graph.replay()
                detail = [v.clone() for v in out[4:]]
            else:
                extend = use_two and not eligible and gated * 2 >= count
                if extend:
                    kind = "two"
                    entry.extends[1].replay()
                graph, out = entry.finishes[int(extend)]
                graph.replay()
            chunks = encode(out, count)
            commits = [0] * self.n
            for i, packet, r in zip(active, chunks, remaining):
                assert 1 <= len(packet) <= r
                ledger[i].extend(packet)
                commits[i] = len(packet)
            stamps.append(1000 * (time.perf_counter() - start))
            emissions.append(dict(kind=kind, gated=gated, live=count, shape=size, commits=commits))
            if preview is not None:
                emissions[-1]["preview"] = preview
            alias.append(detail)
        for event, detail in zip(emissions, alias):
            if event["kind"] == "draft":
                event.update(front=detail[0].tolist(), widths=detail[1].tolist())
            elif detail is not None:
                widths, lanes, cut, m2 = [x.tolist() for x in detail]
                event.update(widths=widths, selected=lanes, cut=cut, second_match=m2)
        assert all(len(x) == self.limit for x in ledger)
        return dict(emissions=emissions, sha=fingerprint(ledger)), ledger, stamps


def run(cache, args):
    w = Chains(cache, args)
    seen = {}
    results = {}
    methods = args.methods.split(",")
    for key in methods:
        diag, ledger, _ = w.run_one(key, True)
        sig = diag["sha"]
        if sig not in seen:
            seen[sig] = w.verify(ledger)
        events = diag["emissions"]
        print(
            "WARM",
            key,
            sig[:12],
            len(seen[sig]),
            len(events),
            [sum(x["kind"] == v for x in events) for v in ("one", "two", "splice", "draft")],
            flush=True,
        )
        results[key] = dict(**diag, ms=[])
    rng = random.Random(971)
    for j in range(args.pairs):
        rng.shuffle(methods)
        for key in methods:
            diag, _, times = w.run_one(key, False)
            assert all(diag[k] == results[key][k] for k in diag)
            results[key]["ms"].append(times)
        print("REP", j + 1, flush=True)
    for name, x in results.items():
        print("CHAIN", name, round(median(r[-1] for r in x["ms"]), 2), flush=True)
    data = dict(
        config=vars(args),
        deterministic=True,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        input_sha=w.sig,
        lengths=w.lengths,
        target_disagreements=seen,
        results=results,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=16, choices=[12, 16, 20])
    p.add_argument("--offset", type=int, default=64)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--template", default="loopmax")
    p.add_argument("--datasets", default="gsm8k")
    p.add_argument("--switch", type=int, default=8)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--methods", default="one,two,switch,splice-4-256,splice-8-256")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    args.groups = 1
    assert os.environ.get("RECLAIM_DETERMINISTIC") == "1" and args.tokens >= 32
    launch(lambda cache: run(cache, args))
