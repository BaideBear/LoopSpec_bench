"""Time real, jointly paused requests through cold KV reload and 32 new tokens.

The histories are distinct unmodified prompts plus greedy generation. Each
prefix is contiguous in the host image while scratch rows are at the end.
The controller sees transfer times through R8 and the end of block one only.
"""

import argparse
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace
import torch

from boundary import panel, FirstBlock
from harness import allocate, prefill, launch
from matched import fingerprint
from pair import encode
from resume import HostPrefix


class Cohort:
    def __init__(self, cache, args, groups):
        from loopmax.sglang.runtime.rounds import RoundCache

        self.args = args
        self.rt = rt = cache.runtime
        self.n = n = args.batch
        capacity = max(sum(map(len, g)) + n * (args.prior - 1) for _, g in groups)
        assert capacity <= 6000
        width = max(len(q) for _, g in groups for q in g) + args.prior - 1 + 128
        assert width <= 4096 and width * n <= 15200
        self.rows = allocate(rt, [width] * n)
        self.row_ids = rt._tensor(self.rows)
        self.slots = rt.table.index_select(0, self.row_ids)[:, :width].flatten().clone()
        self.copy = HostPrefix(rt, self.slots.tolist(), capacity)
        self.tails = {cache._size(i): cache._entry(cache._size(i), 0, 8) for i in range(1, n + 1)}
        self.clean = RoundCache(rt)
        self.clean.depth = 4
        self.bulk = self.clean._entry(n, 0, 8)
        self.cache = RoundCache(rt)
        self.cache.depth = 4
        handle = rt.target.model.recurrent_executor.blocks[0].register_forward_pre_hook(
            self.copy.hook
        )
        try:
            self.entry = self.cache._entry(n, 0, 8)
            self.narrow = {}
            for key in args.methods.split(","):
                if key.startswith("thin-"):
                    from chain_budget import spliced

                    _, k, budget = key.split("-")
                    self.entry.front.replay()
                    self.narrow[key] = spliced(
                        self.cache,
                        self.entry,
                        int(k),
                        int(budget),
                        torch.cuda.graph_pool_handle(),
                        confidence=True,
                    )
        finally:
            handle.remove()
        assert self.copy.keys == set(range(1, 32))
        self.clock = torch.cuda.Event(enable_timing=True)
        self.front = torch.cuda.Event(enable_timing=True)
        self.expand = torch.cuda.Event(enable_timing=True)
        self.final = torch.cuda.Event(enable_timing=True)
        for ev in (self.clock, self.front, self.expand, self.final):
            ev.record()
        torch.cuda.synchronize()
        print("CAPTURED", self.copy.stride, "bytes per token", flush=True)

    def bind(self):
        rt = self.rt
        pos = 0
        base = sum(self.lengths)
        for i, (row, length) in enumerate(zip(self.rows, self.lengths)):
            rt.table[row, :length].copy_(self.slots[pos : pos + length])
            rt.table[row, length : length + 128].copy_(
                self.slots[base + 128 * i : base + 128 * (i + 1)]
            )
            pos += length

    def more(self, ledger, lens, goal):
        rt = self.rt
        live = [i for i, r in enumerate(ledger) if len(r) < goal]
        n = len(live)
        size = next(s for s in (1, 2, 4, 8) if s >= n)
        e = self.tails[size]
        pad = size - n
        e.rows.copy_(rt._tensor([self.rows[i] for i in live] + [0] * pad))
        e.anchors.copy_(rt._tensor([ledger[i][-1] for i in live] + [0] * pad))
        e.visible.copy_(
            rt._tensor([lens[i] + len(ledger[i]) - 1 for i in live] + [0] * pad, torch.int32)
        )
        e.limit.copy_(
            rt._tensor([min(16, goal - len(ledger[i])) for i in live] + [16] * pad, torch.int32)
        )
        e.front.replay()
        graph, out = e.finishes[0]
        graph.replay()
        counts = [0] * self.n
        for i, p in zip(live, encode(out, n), strict=True):
            ledger[i].extend(p)
            counts[i] = len(p)
        return counts

    def prepare(self, seqs):
        args = self.args
        prompt_lens = list(map(len, seqs))
        self.lengths = [k + args.prior - 1 for k in prompt_lens]
        self.bind()
        anchors = prefill(self.rt, self.rows, [self.rt._tensor(q) for q in seqs]).tolist()
        ledger = [[a] for a in anchors]
        while min(map(len, ledger)) < args.prior:
            self.more(ledger, prompt_lens, args.prior)
        self.copy.snapshot(sum(self.lengths))
        self.anchors = self.rt._tensor([r[-1] for r in ledger])
        self.visible = self.rt._tensor(self.lengths, torch.int32)
        return ledger

    def run(self, name):
        if name in self.narrow:
            policy, maximum = "thin", 2
        else:
            policy, maximum = name[:-1], int(name[-1])
        assert (
            policy in ("bulk", "native", "stream", "slack", "coarse", "thin", "ladder", "bytes")
            and 1 <= maximum <= 4
        )
        x = self.copy
        e = self.bulk if policy in ("bulk", "coarse") else self.entry
        self.bind()
        x.erase()
        e.rows.copy_(self.row_ids)
        e.visible.copy_(self.visible)
        e.anchors.copy_(self.anchors)
        e.limit.fill_(16)
        e.room.fill_(maximum)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.clock.record()
        x.stream.wait_event(self.clock)
        x.submit()
        current = torch.cuda.current_stream()
        current.wait_event(x.ready[{"bulk": 31, "coarse": 8}.get(policy, 0)])
        e.front.replay()
        self.front.record()
        depth = 1
        gates = []
        spare = None
        if policy in ("slack", "ladder"):
            self.front.synchronize()
            # The first 42 of 134 planes include every dependency of R8.
            # The projected transfer end uses no future arrivals.
            spare = self.clock.elapsed_time(x.ready[8]) * (134 / 42) - self.clock.elapsed_time(
                self.front
            )
        if policy in ("ladder", "bytes"):
            low, high = self.args.cutoffs if policy == "ladder" else self.args.positions
            score = spare if policy == "ladder" else self.cold
            if score < low:
                name, policy, maximum = "stream1", "stream", 1
            elif score < high:
                name, policy, maximum = "thin-4-128", "thin", 2
            else:
                name, policy, maximum = "stream2", "stream", 2
        for j in range(1, maximum):
            if policy == "thin":
                # The extra shallow pass lives inside the packed verification graph.
                depth = 2
                break
            if policy == "native":
                gates.append(int(e.gated[j - 1]))
                if gates[-1] * 2 < self.n:
                    break
            if policy == "slack" and spare < self.args.costs[j - 1]:
                break
            e.extends[j].replay()
            depth += 1
        self.expand.record()
        if policy == "coarse":
            current.wait_event(x.ready[31])
        if policy == "thin":
            graph, out, _ = self.narrow[name]
        else:
            graph, out = e.finishes[depth - 1]
        graph.replay()
        self.final.record()
        packets = encode(out, self.n)
        times = [1000 * (time.perf_counter() - t0)]
        counts = [list(map(len, packets))]
        # The known anchor belongs to the prefix but its KV is still pending.
        # At the end of this first verification each lane owns length + c KV.
        ledger = [p[: self.args.tokens] for p in packets]
        lens = [l + 1 for l in self.lengths]
        while min(map(len, ledger)) < self.args.tokens:
            counts.append(self.more(ledger, lens, self.args.tokens))
            times.append(1000 * (time.perf_counter() - t0))
        torch.cuda.synchronize()
        gpu = [
            self.clock.elapsed_time(v)
            for v in (x.ready[0], x.ready[8], x.ready[31], self.front, self.expand, self.final)
        ]
        return (
            dict(
                action=name,
                depth=depth,
                ms=times,
                counts=counts,
                phases=gpu,
                gates=gates,
                spare=spare,
                sha=fingerprint(ledger),
                **(dict(path=[a.tolist() for a in out[4:]]) if policy == "thin" else {}),
            ),
            ledger,
        )


def run(cache, args):
    groups = []
    for name in args.datasets.split(","):
        names = name.split("+")
        assert args.batch % len(names) == 0
        params = SimpleNamespace(
            datasets=",".join(names),
            batch=args.batch // len(names),
            offset=args.offset,
            groups=args.groups,
            template="loopmax",
        )
        panels = panel(params)
        for j in range(args.groups):
            seqs = [
                panels[(i % len(names)) * args.groups + j][2][i // len(names)]
                for i in range(args.batch)
            ]
            groups.append(((name, args.offset + j * params.batch), seqs))
    groups = [((ds, idx, f), seqs) for (ds, idx), seqs in groups for f in args.cold]
    w = Cohort(cache, args, groups)
    data = dict(
        config=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        deterministic=True,
        bytes_per_token=w.copy.stride,
        groups=w.copy.groups,
        phases=["draft_ready", "r8_ready", "all_ready", "front", "expanded", "verified"],
        cases=[],
    )
    rng = random.Random(args.seed)
    keys = args.methods.split(",")
    for (dataset, idx, fraction), seqs in groups:
        prefix = w.prepare(seqs)
        # Prefix positions occupy a contiguous physical range. Retain the suffix
        # of that range on-device and actually zero and reload its leading part.
        # These are positions in the concatenated batch, not a per-lane ratio.
        w.cold = sum(w.lengths) * fraction // 100
        assert 1 <= w.cold <= sum(w.lengths)
        w.copy.buffers = [[(h[: w.cold], d[: w.cold]) for h, d in g] for g in w.copy.buffers]
        results = {key: [] for key in keys}
        out = {}
        order = []
        for j in range(args.pairs):
            if j % 2 == 0:
                rng.shuffle(keys)
            else:
                keys.reverse()
            order.append(list(keys))
            for key in keys:
                record, tokens = w.run(key)
                results[key].append(record)
                out[record["sha"]] = tokens
        errors = {}
        for sig, ledger in out.items():
            w.bind()
            target = [x + y for x, y in zip(prefix, ledger, strict=True)]
            reviewer = FirstBlock(
                cache, w.rows, seqs, SimpleNamespace(tokens=args.prior + args.tokens)
            )
            errors[sig] = reviewer.check(target)
        data["cases"].append(
            dict(
                lengths=w.lengths,
                cold=w.cold,
                fraction=fraction,
                dataset=dataset,
                index=idx,
                prompt_sha=fingerprint(seqs),
                prior_sha=fingerprint(prefix),
                order=order,
                results=results,
                disagreements=errors,
            )
        )
        print(
            "BATCH",
            dataset,
            idx,
            sum(w.lengths),
            w.cold,
            [
                (k, v[0]["depth"], sum(v[0]["counts"][0]), round(v[0]["ms"][0], 1))
                for k, v in results.items()
            ],
            "outputs",
            len(out),
            "errors",
            sum(map(len, errors.values())),
            flush=True,
        )
        Path(args.output + ".part").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    Path(args.output).write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cold", type=int, nargs="+", default=[100])
    p.add_argument("--cutoffs", type=float, nargs=2, default=[86, 115])
    p.add_argument("--positions", type=int, nargs=2, default=[2600, 3450])
    p.add_argument("--batch", type=int, default=4, choices=[2, 4, 8])
    p.add_argument("--groups", type=int, default=3)
    p.add_argument("--prior", type=int, default=16)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--datasets", default="math500,gsm8k")
    p.add_argument("--offset", type=int, default=12)
    p.add_argument("--seed", type=int, default=371)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--methods", default="bulk1,stream1,stream2,native2,native4,slack4")
    p.add_argument("--costs", type=float, nargs=3, default=[96, 145, 185])
    p.add_argument("--output", required=True)
    args = p.parse_args()
    assert (
        os.environ.get("RECLAIM_DETERMINISTIC") == "1"
        and 1 <= args.tokens <= 64
        and 1 <= args.prior <= 64
    )
    if any(x in args.methods for x in ("ladder", "bytes")):
        assert args.batch == 8 and "thin-4-128" in args.methods.split(",")
    launch(lambda cache: run(cache, args))
