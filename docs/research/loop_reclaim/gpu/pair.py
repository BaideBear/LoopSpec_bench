"""Two consecutive real LoopMax rounds. Keep both A progress and B work in the interval."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median

import torch
from harness import ROOT, allocate, prefill, launch


def panel(rt, n, p, offset):
    path = ROOT / "runtime/data/loopspec_bench/cohort.json"
    cohort = json.loads(path.read_text())["records"]
    seqs = [x["input_ids_by_model"]["huginn-3.5b"] for x in cohort if x["dataset"] == "gsm8k"]
    # A geometry fixture: append one real query to four preceding questions.
    # This is not a few-shot accuracy benchmark. No answers enter the input.
    contexts = [sum(seqs[j : j + 5], []) for j in range(offset, offset + n)]
    b = sum(seqs[offset + n : offset + n + 16], [])[:p]
    assert len(contexts) == n and len(b) == p
    sig = hashlib.sha256(json.dumps([contexts, b]).encode()).hexdigest()
    return [rt._tensor(t) for t in contexts], rt._tensor(b), sig


def shape(active, p, kind, slabs):
    if p == 0:
        return active, 0
    if kind == "fine":
        return active, p + 6
    tile = next(x for x in slabs if x >= p + 6)
    return (32 if kind == "stock" else active), tile


def encode(out, n):
    counts = out[1][:n].cpu().tolist()
    return [row[:count] for row, count in zip(out[0][:n].tolist(), counts)]


class Pair:
    def __init__(self, cache, args):
        self.cache = cache
        self.rt = rt = cache.runtime
        self.n = n = args.active
        self.p = p = args.prompt
        a, self.b, self.sig = panel(rt, n, p, args.offset)
        self.lengths = [t.numel() for t in a]
        self.rows = rows = allocate(rt, [k + 48 for k in self.lengths] + [p + 16])
        self.anchor = torch.cat(
            [prefill(rt, rows[j : j + min(n - j, 4)], a[j : j + 4]) for j in range(0, n, 4)]
        )
        self.initial = rt._tensor(self.lengths, torch.int32)
        self.first = prefill(rt, [rows[-1]], [self.b]).item()
        self.pad = {}
        self.layout = {}
        self.probe = cache._entry(n + 1, 0, 8)
        self.probe.rows.copy_(rt._tensor(rows))
        self.probe.visible[n] = p
        self.probe.anchors[n] = self.first

    def get(self, kind, lo, hi):
        from loopmax.sglang.runtime.rounds import slab_layout

        n, rt = self.n, self.rt
        size, slab = shape(n, hi - lo, kind, self.cache.slabs)
        entry = self.cache._entry(size, slab, 8)
        assert entry is not None
        if size not in self.pad:
            self.pad[size] = rt._tensor(self.rows[:n] + [0] * (size - n))
        key = (lo, hi, slab)
        if slab and key not in self.layout:
            self.layout[key] = slab_layout(
                rt, [slab], 6, self.b[lo:hi], rt._tensor(self.rows[-1:]), [hi - lo]
            )[1:]
        return entry, size, self.pad[size], self.layout.get(key), lo

    def run(self, kind, x):
        first = self.get(kind, 0, x)
        second = self.get(kind, x, self.p)
        n = self.n

        def step(desc, anchor, length):
            entry, size, rows, layout, prefix = desc
            entry.rows.copy_(rows)
            entry.anchors[:n].copy_(anchor[:n])
            entry.visible[:n].copy_(length[:n])
            if size > n:
                entry.anchors[n:].zero_()
                entry.visible[n:].zero_()
            if layout is not None:
                entry.slab.load(*layout)
                entry.first.prefix[size].fill_(prefix)
            entry.front.replay()
            graph, out = entry.finishes[0]
            graph.replay()
            # Graph pools may reuse outputs across shapes. Keep a private copy.
            return tuple(t.clone() for t in out)

        start, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start.record()
        one = step(first, self.anchor, self.initial)
        mid.record()
        two = step(second, one[2], one[3])
        end.record()
        end.synchronize()
        b = (two if x < self.p else one)[5][0].item()
        a1, a2 = encode(one, n), encode(two, n)
        # Untimed continuation reads the live KV of A and B after both steps.
        probe = self.probe
        probe.visible[:n].copy_(two[3][:n])
        probe.anchors[:n].copy_(two[2][:n])
        probe.anchors[n] = b
        probe.front.replay()
        graph, out = probe.finishes[0]
        graph.replay()
        future = encode(out, n + 1)
        return [start.elapsed_time(mid), mid.elapsed_time(end)], (a1, a2, b, future)


def measure(pair, plans, args):
    reference = pair.run("tight", 0)[1]
    n = pair.n

    def checks(out):
        return dict(
            a1=out[0] == reference[0],
            a2=out[1] == reference[1],
            first=out[2] == reference[2] == pair.first,
            next_A=out[3][:n] == reference[3][:n],
            next_B=out[3][n] == reference[3][n],
        )

    results = {}
    for name, plan in plans.items():
        ms, out = pair.run(*plan)
        results[name] = dict(plan=plan, checks=checks(out), ms=[])
        print("WARM", name, [round(t, 2) for t in ms], checks(out), flush=True)
    order = list(plans)
    rng = random.Random(223)
    for i in range(args.pairs):
        rng.shuffle(order)
        for name in order:
            ms, out = pair.run(*plans[name])
            assert checks(out) == results[name]["checks"], name
            results[name]["ms"].append(ms)
    for name, info in results.items():
        samples = info["ms"]
        print("PAIR", name, *(round(median(map(op, samples)), 2) for op in [sum, max]), flush=True)
    payload = dict(
        config=vars(args),
        sha256=pair.sig,
        contexts=pair.lengths,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        reference_commits=[sum(map(len, a)) for a in reference[:2]],
        reference_sha256=hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
        results=results,
    )
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")


def run(cache, args):
    pair = Pair(cache, args)
    plans = {
        "stock": ("stock", 0),
        "tight": ("tight", 0),
        "fine": ("fine", 0),
        "early": ("fine", args.prompt),
    }
    for x in args.advance:
        plans[f"fine{x}"] = ("fine", x)
    plans["bucket16"] = ("tight", 16)
    measure(pair, plans, args)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--active", type=int, default=18)
    parser.add_argument("--prompt", type=int, default=327)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=9)
    parser.add_argument("--advance", nargs="+", type=int, default=[16, 32, 64, 128, 160])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assert (
        0 < args.active <= 32
        and args.prompt > 16
        and all(0 < x < args.prompt for x in args.advance)
    )
    return args


if __name__ == "__main__":
    args = arguments()
    launch(lambda cache: run(cache, args))
