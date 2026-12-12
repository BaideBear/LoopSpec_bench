"""Closed backlog, FIFO admission on completion, timed prefill and host packet delivery.

The request id is distinct from the physical slot. A slot is only recycled
after a request returns exactly its requested number of outputs (ignore EOS).
No prefix sharing, no networking, no graph capture in a measured interval.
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
from chain_budget import Chains, spliced
from harness import launch
from matched import fingerprint
from pair import encode


class Refill(Chains):
    def __init__(self, cache, args):
        from loopmax.sglang.runtime.rounds import SLAB_SEQS

        cols = len(args.datasets.split(","))
        assert args.requests % cols == 0 and args.requests >= args.batch
        params = vars(args).copy()
        params["batch"] = args.requests // cols
        groups = panel(SimpleNamespace(**params))
        self.queue = [groups[i % cols][2][i // cols] for i in range(args.requests)]
        super().__init__(cache, args, queue=self.queue)
        rt = self.rt
        first = self.double._entry(self.n, 0, 8)
        for key in args.methods.split(","):
            if key.startswith("conf-"):
                _, k, budget = key.split("-")
                self.branches[key] = spliced(
                    self.double, first, int(k), int(budget), self.pool, confidence=True
                )
        self.lens = list(map(len, self.queue))
        idx = rt._tensor(self.rows)
        self.mapping = rt.table.index_select(0, idx).clone()
        self.row_ids = idx
        self.slab_seqs = SLAB_SEQS
        self.inputs = [rt._tensor(q) for q in self.queue]
        self.slabs = {}
        # Enumerate every legal contiguous FIFO prompt group, not just shapes
        # encountered under a preferred scheduling policy.
        for i in range(args.requests):
            for k in range(1, min(args.prefill, args.requests - i) + 1):
                need = sum(self.lens[i : i + k]) + SLAB_SEQS - k + 1
                slab = next((s for s in cache.slabs if s >= need), None)
                if slab is None:
                    break
                self.slabs[i, k] = slab
        for s in sorted(set(self.slabs.values())):
            assert cache._prefill_entry(s) is not None
        for n in sorted({cache._size(i) for i in range(1, self.n + 1)}):
            assert self.single._entry(n, 0, 8) is not None
            # LoopMax captures one size per lane count above 16. Large double
            # graphs are unnecessary when the tail is the only two-block path.
            if (
                "two" in args.methods.split(",")
                or n <= cache._size(args.switch)
                or (self.branches and n == self.n)
            ):
                assert self.double._entry(n, 0, 8) is not None
        assert all((i, 1) in self.slabs for i in range(args.requests))
        print("CAPTURED", sorted(cache.prefills), flush=True)

    def check_all(self, ledger):
        errors = []
        for i in range(0, len(self.queue), 4):
            prompts = self.queue[i : i + 4]
            reviewer = FirstBlock(self.single, self.rows[: len(prompts)], prompts, self.args)
            errors.extend([i + j, k] for j, k in reviewer.check(ledger[i : i + 4]))
        return errors

    def admit(self, i, slots):
        from loopmax.sglang.runtime.rounds import slab_layout

        k = len(slots)
        slab, ids, rows, widths = slab_layout(
            self.rt,
            self.single.slabs,
            self.slab_seqs,
            torch.cat(self.inputs[i : i + k]),
            self.rt._tensor([self.rows[s] for s in slots]),
            self.lens[i : i + k],
        )
        assert slab == self.slabs[i, k]
        entry = self.single.prefills[slab]
        entry.slab.load(ids, rows, widths)
        entry.graph.replay()
        return slab, entry.tokens[:k].tolist()

    def decode(self, method, slots, live, ledger):
        rt = self.rt
        n = len(live)
        size = self.single._size(n)
        pad = size - n
        remaining = [self.limit - len(ledger[i]) for i in live]
        branch = method in self.branches and size == self.n
        double = method == "two" or branch or (method != "one" and n <= self.args.switch)
        source = self.double if double else self.single
        entry = source.graphs[size, 0, 8]
        entry.rows.copy_(rt._tensor([self.rows[s] for s in slots] + [0] * pad))
        entry.visible.copy_(
            rt._tensor([self.lens[i] + len(ledger[i]) - 1 for i in live] + [0] * pad, torch.int32)
        )
        entry.anchors.copy_(rt._tensor([ledger[i][-1] for i in live] + [0] * pad))
        entry.limit.copy_(rt._tensor([min(16, r) for r in remaining] + [16] * pad, torch.int32))
        room = [1 + int(r >= 32 and double) for r in remaining]
        entry.room.copy_(rt._tensor(room + [1] * pad, torch.int32))
        detail = None
        gated = 0
        if method in self.compact and size == self.n:
            kind = method.split("-")[0]
            graph, out, _ = self.compact[method]
            graph.replay()
            detail = [out[5].clone(), out[4].clone()]
        else:
            entry.front.replay()
            if double and 2 in room:
                gated = int(entry.gated[0])
            take = False
            if branch:
                k = int(method.split("-")[1])
                threshold = self.args.min_gated
                if threshold is None:
                    threshold = (k + 1) // 2 if method.startswith("conf-") else k
                take = room.count(2) >= k and gated >= threshold
            if take:
                kind = "splice"
                graph, out, _ = self.branches[method]
                graph.replay()
                detail = [x.clone() for x in out[4:]]
            else:
                extend = double and not branch and gated * 2 >= n
                kind = "two" if extend else "one"
                if extend:
                    entry.extends[1].replay()
                graph, out = entry.finishes[int(extend)]
                graph.replay()
        packets = encode(out, n)
        for i, p, r in zip(live, packets, remaining, strict=True):
            assert 1 <= len(p) <= r
            ledger[i].extend(p)
        return dict(kind=kind, shape=size, gated=gated, commits=list(map(len, packets))), detail

    def serve(self, method):
        self.rt.table.index_copy_(0, self.row_ids, self.mapping)
        ledger = [[] for _ in self.queue]
        owners = {}
        idx = 0
        events = []
        stamps = []
        details = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while owners or idx < len(self.queue):
            if len(owners) < self.n and idx < len(self.queue):
                free = [s for s in range(self.n) if s not in owners]
                k = min(len(free), len(self.queue) - idx, self.args.prefill)
                while (idx, k) not in self.slabs:
                    k -= 1
                slots = free[:k]
                live = list(range(idx, idx + k))
                slab, anchors = self.admit(idx, slots)
                for s, i, a in zip(slots, live, anchors, strict=True):
                    ledger[i].append(a)
                    owners[s] = i
                idx += k
                event = dict(kind="prefill", shape=slab, commits=[1] * k)
                detail = None
            else:
                slots = sorted(owners)
                live = [owners[s] for s in slots]
                event, detail = self.decode(method, slots, live, ledger)
                for s, i in zip(slots, live, strict=True):
                    if len(ledger[i]) == self.limit:
                        del owners[s]
            stamps.append(round(1000 * (time.perf_counter() - t0), 4))
            event.update(slots=slots, requests=live)
            events.append(event)
            details.append(detail)
        for event, detail in zip(events, details, strict=True):
            if detail:
                names = (
                    ["widths", "selected", "cut", "second_match", "scores"]
                    if event["kind"] == "splice"
                    else ["widths", "front"]
                )
                event.update({k: x.tolist() for k, x in zip(names, detail)})
        assert all(len(x) == self.limit for x in ledger)
        return dict(events=events, sha=fingerprint(ledger)), ledger, stamps


def run(cache, args):
    work = Refill(cache, args)
    data = dict(
        schema=2,
        config=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        deterministic=True,
        input_sha=fingerprint(work.queue),
        lengths=work.lens,
        slabs=cache.slabs,
        order=[],
        results={},
        target_disagreements={},
    )
    methods = args.methods.split(",")
    random.Random(args.seed).shuffle(methods)
    # The capture routine warms each graph on device. Reversing the full
    # execution order in the second pass balances first/last positions.
    for j in range(args.pairs):
        order = methods if j % 2 == 0 else methods[::-1]
        data["order"].append(order)
        for key in order:
            diag, ledger, stamps = work.serve(key)
            result = data["results"].setdefault(key, dict(**diag, ms=[]))
            assert all(result[k] == v for k, v in diag.items())
            result["ms"].append(stamps)
            sig = diag["sha"]
            if sig not in data["target_disagreements"]:
                data["target_disagreements"][sig] = work.check_all(ledger)
            print(
                "REFILL",
                j,
                key,
                len(diag["events"]),
                sig[:10],
                round(stamps[-1], 2),
                len(data["target_disagreements"][sig]),
                flush=True,
            )
            Path(args.output + ".part").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    data["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    if args.prefix_table:
        from prefix_table import capture

        assert data["target_disagreements"] == {sig: []}
        data["prefix_table"] = capture(work, ledger)
    Path(args.output).write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=16, choices=[12, 16, 32])
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--offset", type=int, default=96)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--template", default="loopmax", choices=["loopmax", "cohort"])
    p.add_argument("--datasets", default="humaneval,gsm8k")
    p.add_argument("--prefill", type=int, default=4, choices=[1, 2, 4, 6])
    p.add_argument("--min-gated", type=int, help="Common minimum number passing m >= 8")
    p.add_argument("--switch", type=int, default=8)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--seed", type=int, default=971)
    p.add_argument("--methods", default="one,two,draft-192-192,splice-6-256,conf-6-256")
    p.add_argument(
        "--prefix-table", action="store_true", help="Collect all single-block states after timing"
    )
    p.add_argument("--output", required=True)
    args = p.parse_args()
    args.groups = 1
    assert os.environ.get("RECLAIM_DETERMINISTIC") == "1" and args.tokens >= 32 and args.pairs > 0
    assert 0 <= args.switch < args.batch
    assert not args.prefix_table or args.batch == 32
    assert len(set(args.methods.split(","))) == len(args.methods.split(","))
    for m in args.methods.split(","):
        if m not in ("one", "two", "switch"):
            k, a, b = m.split("-")
            assert k in ("draft", "flat", "defer", "conf", "splice")
            if k == "defer":
                assert int(a) == args.batch * 16 and args.batch < int(b) < int(a)
    launch(lambda cache: run(cache, args))
