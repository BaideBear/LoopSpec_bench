"""Restore a paused Huginn decode from host KV. No resident prefix or dummy transfer.

Prioritize the prelude, last core and final coda read by the LoopMax drafter.
Signal one event per recurrence on a copy stream. Exact target attention on
the compute stream must wait for the corresponding KV planes. Test how many
blocks fit under the transfer, including native gate decisions.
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


class HostPrefix:
    def __init__(self, rt, slots, capacity):
        self.stream = torch.cuda.Stream()
        self.ready = {j: torch.cuda.Event(external=True, enable_timing=True) for j in range(32)}
        self.model = m = rt.target.model
        assert (
            m.core_start,
            m.core_layers,
            m.shallow_steps,
            m.recurrent_steps,
            m.coda_start,
            m.end_layer,
        ) == (2, 4, 8, 32, 130, 134)
        groups = [[0, 1, *range(126, 132)]]
        for loop in range(1, 32):
            groups.append([*range(2 + 4 * (loop - 1), 2 + 4 * loop)])
        groups[8] += [132, 133]
        assert sorted(sum(groups, [])) == list(range(134))
        self.groups = groups
        pool = rt.target.runner.token_to_kv_pool
        start = slots[0]
        assert slots == list(range(start, start + len(slots)))
        self.views = [
            [t[start : start + capacity] for p in g for t in pool.get_kv_buffer(p)] for g in groups
        ]
        template = self.views[0][0]
        assert all(
            t.shape == template.shape and t.is_contiguous() and t.dtype == torch.bfloat16
            for g in self.views
            for t in g
        )
        self.host = torch.empty((268, *template.shape), dtype=template.dtype, pin_memory=True)
        self.stride = self.host.nbytes // capacity
        for ev in self.ready.values():
            ev.record()
        self.keys = set()

    def hook(self, module, inputs):
        plane = module.self_attn.attn.layer_id
        if plane < 2 or 126 <= plane < 132:
            idx = 0
        elif plane >= 132:
            idx = 8
        else:
            idx = (plane - 2) // 4 + 1
        # First attention of each recurrence. R8 coda joins the R8 group.
        if plane == 2 + 4 * (idx - 1) and 0 < idx < 32:
            self.keys.add(idx)
            torch.cuda.current_stream().wait_event(self.ready[idx])

    def snapshot(self, n):
        self.buffers = []
        i = 0
        for group in self.views:
            pairs = []
            for v in group:
                d, h = v[:n], self.host[i, :n]
                h.copy_(d, non_blocking=True)
                pairs.append((h, d))
                i += 1
            self.buffers.append(pairs)
        torch.cuda.synchronize()
        assert i == 268

    def erase(self):
        for group in self.buffers:
            for _, d in group:
                d.zero_()

    def submit(self):
        with torch.cuda.stream(self.stream):
            for i, group in enumerate(self.buffers):
                for h, d in group:
                    d.copy_(h, non_blocking=True)
                self.ready[i].record(self.stream)


class Resume:
    def __init__(self, cache, args):
        from loopmax.sglang.runtime.rounds import RoundCache

        self.rt = rt = cache.runtime
        self.args = args
        capacity = max(args.lengths)
        size = capacity + 128
        assert size <= 4096 and capacity <= 3584
        self.rows = allocate(rt, [size])
        self.row = self.rows[0]
        self.slots = rt.table[self.row, :size].clone()
        self.copy = HostPrefix(rt, self.slots.tolist(), capacity)
        self.tail = cache._entry(1, 0, 8)
        self.clean = RoundCache(rt)
        self.clean.depth = 4
        self.bulk = self.clean._entry(1, 0, 8)
        self.cache = RoundCache(rt)
        self.cache.depth = 4
        handle = rt.target.model.recurrent_executor.blocks[0].register_forward_pre_hook(
            self.copy.hook
        )
        try:
            self.entry = self.cache._entry(1, 0, 8)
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

    def prepare(self, prompt):
        self.rt.table[self.row, : len(self.slots)].copy_(self.slots)
        first = prefill(self.rt, self.rows, [self.rt._tensor(prompt)])
        prefix = list(prompt)
        anchor = int(first[0])
        generated = [anchor]
        while len(generated) < self.args.prior:
            packet = self.more(anchor, len(prefix))
            packet = packet[: self.args.prior - len(generated)]
            prefix.extend([anchor] + packet[:-1])
            generated.extend(packet)
            anchor = packet[-1]
        self.n = len(prefix)
        self.anchor = anchor
        self.copy.snapshot(self.n)
        return generated

    def more(self, anchor, length):
        e = self.tail
        e.rows.fill_(self.row)
        e.anchors.fill_(anchor)
        e.visible.fill_(length)
        e.limit.fill_(16)
        e.front.replay()
        graph, out = e.finishes[0]
        graph.replay()
        return encode(out, 1)[0]

    def run(self, name):
        policy = name[:-1]
        maximum = int(name[-1])
        assert policy in ("bulk", "stream", "native", "coarse") and 1 <= maximum <= 4
        x = self.copy
        e = self.bulk if policy in ("bulk", "coarse") else self.entry
        self.rt.table[self.row, : len(self.slots)].copy_(self.slots)
        x.erase()
        e.rows.fill_(self.row)
        e.anchors.fill_(self.anchor)
        e.visible.fill_(self.n)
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
        for j in range(1, maximum):
            if policy == "native" and not int(e.gated[j - 1]):
                break
            e.extends[j].replay()
            depth += 1
        self.expand.record()
        if policy == "coarse":
            current.wait_event(x.ready[31])
        graph, out = e.finishes[depth - 1]
        graph.replay()
        self.final.record()
        generated = encode(out, 1)[0]
        times = [1000 * (time.perf_counter() - t0)]
        counts = [len(generated)]
        while len(generated) < self.args.tokens:
            packet = self.more(generated[-1], self.n + len(generated))
            generated.extend(packet)
            times.append(1000 * (time.perf_counter() - t0))
            counts.append(len(packet))
        torch.cuda.synchronize()
        gpu = [
            self.clock.elapsed_time(v)
            for v in (x.ready[0], x.ready[8], x.ready[31], self.front, self.expand, self.final)
        ]
        return dict(ms=times, counts=counts, depth=depth, phases=gpu), generated


def run(cache, args):
    w = Resume(cache, args)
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
    params = SimpleNamespace(
        datasets=args.datasets,
        batch=args.samples + 16,
        offset=args.offset,
        groups=1,
        template="loopmax",
    )
    panels = panel(params)
    rng = random.Random(args.seed)
    keys = args.methods.split(",")
    for n in args.lengths:
        for i in range(args.samples):
            dataset, offset, seqs, _ = panels[i % len(panels)]
            need = n - args.prior + 1
            assert need >= len(seqs[i])
            pad = sum(seqs[args.samples :], [])
            tail = need - len(seqs[i])
            q = (pad * (1 + tail // len(pad)))[:tail] + seqs[i]
            prefix = w.prepare(q)
            assert w.n == n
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
                    sig = fingerprint(tokens[: args.tokens])
                    out[sig] = tokens[: args.tokens]
                    record["sha"] = sig
            errors = {}
            for sig, seq in out.items():
                target = prefix + seq
                reviewer = FirstBlock(cache, w.rows, [q], SimpleNamespace(tokens=len(target)))
                errors[sig] = reviewer.check([target])
            data["cases"].append(
                dict(
                    context=n,
                    dataset=dataset,
                    index=offset + i,
                    prompt_sha=fingerprint(q),
                    prior_sha=fingerprint(prefix),
                    order=order,
                    results=results,
                    disagreements=errors,
                )
            )
            print(
                "RESTORE",
                n,
                dataset,
                [(k, v[0]["counts"][0], round(v[0]["ms"][0], 1)) for k, v in results.items()],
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
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 3072])
    p.add_argument("--prior", type=int, default=16)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--datasets", default="humaneval,gsm8k")
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--offset", type=int, default=68)
    p.add_argument("--seed", type=int, default=971)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--methods", default="bulk1,coarse1,stream1,native4,stream2,stream3,stream4")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    assert (
        os.environ.get("RECLAIM_DETERMINISTIC") == "1"
        and 1 <= args.tokens <= 64
        and 1 <= args.prior <= 64
    )
    launch(lambda cache: run(cache, args))
