"""Single-GPU KV exchange with live hot decodes and one physical slot range.

Group A must leave, group B replaces it, H stays resident. D2H of A and
H2D of B intersect in every plane. Events enforce both the overwrite barrier
and the distinct read dependencies of the LoopMax drafter and verifier.
"""

import argparse
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace
import torch

from boundary import FirstBlock, panel
from chain_budget import spliced
from harness import allocate, launch, prefill
from matched import fingerprint
from pair import encode
from resume import HostPrefix
from resume_batch import Cohort


# All output targets include exactly this many additional tokens per request.
# The oldest round can use up to 16 hot tokens before a two-block join.
def load_cases(args):
    def group(dataset, offset):
        params = SimpleNamespace(
            datasets=dataset, batch=4, offset=offset, groups=args.groups, template="loopmax"
        )
        return [x[2] for x in panel(params)]

    a = group(args.outgoing, args.start)
    b = group(args.incoming, args.start + 4 * args.groups)
    hot = group(args.hot, args.start + 8 * args.groups)
    return list(zip(a, b, hot, strict=True))


class Exchange(Cohort):
    def __init__(self, cache, args, cases):
        from loopmax.sglang.runtime.rounds import RoundCache

        self.rt = rt = cache.runtime
        self.n = 8
        self.args = args

        def span(g):
            return sum(map(len, g)) + len(g) * (args.prior - 1)

        # Reserve a range shared by A and B. H has disjoint, permanent rows.
        # Each live request gets 128 speculative slots beyond its prefix.
        self.cap = max(max(span(a), span(b)) for a, b, h in cases)
        self.hcap = max(span(h) for a, b, h in cases)
        self.total = self.cap + self.hcap + 128 * 8
        assert self.cap <= 5600 and self.total <= 15200
        assert all(self.total < span(a) + span(b) + span(h) + 8 * 128 for a, b, h in cases)
        q, r = divmod(self.total, 8)
        widths = [q + int(i < r) for i in range(8)]
        self.rows = allocate(rt, widths)
        self.row_ids = rt._tensor(self.rows)
        self.slots = torch.cat([rt.table[j, :k] for j, k in zip(self.rows, widths)]).clone()
        self.copy = HostPrefix(rt, self.slots.tolist(), self.cap)
        self.initial = torch.empty_like(self.copy.host, device="cpu", pin_memory=True)
        self.saved = torch.empty_like(self.copy.host, device="cpu", pin_memory=True)
        self.tails = {n: cache._entry(n, 0, 8) for n in (1, 2, 4, 8)}
        self.clock = torch.cuda.Event(enable_timing=True)
        self.off = torch.cuda.Stream()
        self.sent = [torch.cuda.Event(enable_timing=True) for _ in self.copy.groups]
        self.front = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.written = torch.cuda.Event(enable_timing=True)
        self.posted = torch.cuda.Event(enable_timing=True)
        self.packet = torch.empty((4, 17), dtype=torch.long, device="cpu", pin_memory=True)
        for ev in (self.clock, self.front, self.end, self.written, self.posted, *self.sent):
            ev.record()
        self.cache = RoundCache(rt)
        self.cache.depth = 2
        handle = rt.target.model.recurrent_executor.blocks[0].register_forward_pre_hook(
            self.copy.hook
        )
        try:
            e = self.entry = self.cache._entry(8, 0, 8)
            e.front.replay()
            self.thin = spliced(
                self.cache, e, 4, 128, torch.cuda.graph_pool_handle(), confidence=True
            )
        finally:
            handle.remove()
        assert self.copy.keys == set(range(1, 32))
        torch.cuda.synchronize()
        print("CAPTURED", self.cap, self.hcap, self.total, flush=True)

    def bind(self):
        start = 0
        for i, (row, k) in enumerate(zip(self.rows, self.lengths, strict=True)):
            if i == 4:
                start = self.cap
            dst = self.rt.table[row]
            dst[:k].copy_(self.slots[start : start + k])
            base = self.cap + self.hcap + 128 * i
            dst[k : k + 128].copy_(self.slots[base : base + 128])
            start += k
            assert start <= (self.cap if i < 4 else self.cap + self.hcap)

    def prompt(self, seqs):
        lens = list(map(len, seqs))
        self.lengths = [k + self.args.prior - 1 for k in lens]
        self.bind()
        first = prefill(self.rt, self.rows, [self.rt._tensor(q) for q in seqs])
        ledger = [[t] for t in first.tolist()]
        while min(map(len, ledger)) < self.args.prior:
            self.more(ledger, lens, self.args.prior)
        return ledger

    def make(self, a, b, h):
        # Both initial states are real target continuations. There is only
        # one device arena, so take a cold snapshot before loading the other.
        self.prefix = self.prompt(b + h)
        self.inlen = self.lengths
        self.b = sum(self.inlen[:4])
        self.copy.snapshot(self.b)
        self.outprefix = self.prompt(a + h)
        self.outlen = self.lengths
        self.a = sum(self.outlen[:4])
        assert self.prefix[4:] == self.outprefix[4:] and self.inlen[4:] == self.outlen[4:]
        self.outbuf = []
        idx = 0
        for views in self.copy.views:
            current = []
            for view in views:
                d = view[: self.a]
                self.initial[idx, : self.a].copy_(d, non_blocking=True)
                current.append((d, self.saved[idx, : self.a]))
                idx += 1
            self.outbuf.append(current)
        assert idx == 268
        torch.cuda.synchronize()
        self.reference = self.probe()
        self.lengths = self.inlen

    def probe(self):
        # Consume the same pending anchors after reloading A and compare one
        # full continuation per lane. No B positions are read in this check.
        e = self.tails[4]
        e.rows.copy_(self.row_ids[:4])
        e.visible.copy_(self.rt._tensor(self.outlen[:4], torch.int32))
        e.anchors.copy_(self.rt._tensor([p[-1] for p in self.outprefix[:4]]))
        e.limit.fill_(16)
        e.front.replay()
        graph, out = e.finishes[0]
        graph.replay()
        return fingerprint(encode(out, 4))

    def restore_a(self, source):
        self.lengths = self.outlen
        self.bind()
        idx = 0
        for group in self.outbuf:
            for d, _ in group:
                d.copy_(source[idx, : self.a], non_blocking=True)
                idx += 1
        if self.a < self.b:
            for group in self.copy.views:
                for d in group:
                    d[self.a : self.b].zero_()
        self.lengths = self.inlen

    def submit(self, serial, *, packet=None, after=None):
        x = self.copy
        self.off.wait_event(self.clock)
        x.stream.wait_event(self.clock)

        def receive(j):
            with torch.cuda.stream(x.stream):
                x.stream.wait_event(self.sent[-1 if serial else j])
                for h, d in x.buffers[j]:
                    d.copy_(h, non_blocking=True)
                x.ready[j].record(x.stream)

        for j, group in enumerate(self.outbuf):
            with torch.cuda.stream(self.off):
                for d, h in group:
                    h.copy_(d, non_blocking=True)
                self.sent[j].record(self.off)
                if packet is not None and j == after:
                    # Insert the small, verified host packet between D2H
                    # plane groups. Never read an unverified hot token.
                    self.off.wait_event(self.written)
                    self.packet.copy_(packet, non_blocking=True)
                    self.posted.record(self.off)
            if not serial:
                receive(j)
        if serial:
            for j in range(len(self.sent)):
                receive(j)

    def prime(self, ledger, rule):
        e = self.entry
        rt = self.rt
        target = self.args.tokens
        assert all(
            target - len(p) + 1 >= (32 if rule in ("two", "thin", "gate") else 16) for p in ledger
        )
        e.rows.copy_(self.row_ids)
        e.visible.copy_(
            rt._tensor([l + len(p) - 1 for l, p in zip(self.inlen, ledger)], torch.int32)
        )
        e.anchors.copy_(rt._tensor([p[-1] for p in ledger]))
        e.limit.fill_(16)
        e.room.fill_(1 if rule == "one" else 2)

    def join(self, ledger, rule, preloaded=False):
        e = self.entry
        if not preloaded:
            self.prime(ledger, rule)
        torch.cuda.current_stream().wait_event(self.copy.ready[0])
        e.front.replay()
        self.front.record()
        gate = None
        if rule == "gate":
            gate = int(e.gated[0])
            rule = "two" if gate >= 4 else "one"
        if rule == "thin":
            graph, out, _ = self.thin
        else:
            if rule == "two":
                e.extends[1].replay()
            graph, out = e.finishes[int(rule == "two")]
        graph.replay()
        self.end.record()
        packets = encode(out, 8)
        for p, chunk in zip(ledger, packets, strict=True):
            p.extend(chunk)
        return list(map(len, packets)), rule, gate, out

    def overlap(self, ledger, name, stamp):
        # Compare the same token path to 1-one. Keep the single hot
        # predecessor's R32 verdict on device for the merged successor.
        placement, rule = name.split("-")
        self.prime(ledger, rule)
        e = self.entry
        h = self.tails[4]
        h.rows.copy_(e.rows[4:])
        h.anchors.copy_(e.anchors[4:])
        h.visible.copy_(e.visible[4:])
        h.limit.fill_(16)
        h.front.replay()
        graph, out = h.finishes[0]
        graph.replay()
        packet = torch.cat((out[1].long()[:, None], out[0].long()), 1)
        self.written.record()
        e.anchors[4:].copy_(out[2])
        e.visible[4:].copy_(out[3])
        # All work is enqueued on the same compute stream. Exchange starts
        # from the clock event and may progress during the hot computation.
        after = 31 if placement == "late" else self.args.post_after
        self.submit(False, packet=packet, after=after)
        self.posted.synchronize()
        counts = [0] * 4
        for lane, row in enumerate(self.packet.tolist(), 4):
            k = row[0]
            assert 1 <= k <= 16
            ledger[lane].extend(row[1 : k + 1])
            counts.append(k)
        stamp(counts)
        if placement == "wait":
            torch.cuda.current_stream().wait_event(self.copy.ready[31])
        return self.join(ledger, rule, preloaded=True)

    def serve(self, name):
        # Stage the identical outgoing state on the GPU outside the clock.
        # Incoming slots are occupied by a different real prefix until DMA.
        self.restore_a(self.initial)
        self.saved[:, 0].zero_()
        self.saved[:, self.a - 1].zero_()
        self.bind()
        ledger = [[p[-1]] for p in self.prefix]
        steps = []
        times = []
        target = self.args.tokens
        x = self.copy
        serial = name == "serial"
        warm = 0
        gate = None
        detail = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.clock.record()
        early = name.split("-")[0] in ("post", "late", "wait")
        if not early:
            self.submit(serial)

        def stamp(counts):
            steps.append(counts)
            times.append(1000 * (time.perf_counter() - t0))

        def hot():
            # Mark B as inactive for this isolated hot round. Its output
            # ledger remains unchanged. The pending anchor is already present.
            fake = [[0] * (target + 1) for _ in range(4)] + ledger[4:]
            stamp(self.more(fake, self.inlen, target + 1))

        if early:
            warm = 1
            counts, actual, gate, out = self.overlap(ledger, name, stamp)
            stamp(counts)
            if actual == "thin":
                detail = out[4:]
        elif name in ("serial", "drain"):
            while not x.ready[31].query() and min(map(len, ledger[4:])) < target + 1:
                hot()
                warm += 1
            torch.cuda.current_stream().wait_event(x.ready[31])
            actual = "drain"
        else:
            count, mode = name.split("-")
            if count == "barrier":
                torch.cuda.current_stream().wait_event(x.ready[31])
            else:
                for _ in range(int(count)):
                    hot()
                    warm += 1
            counts, actual, gate, out = self.join(ledger, mode)
            stamp(counts)
            if actual == "thin":
                detail = out[4:]
        while min(map(len, ledger)) < target + 1:
            stamp(self.more(ledger, self.inlen, target + 1))
        assert all(len(p) == target + 1 for p in ledger)
        result = [p[1:] for p in ledger]
        torch.cuda.synchronize()

        def ms(ev):
            return self.clock.elapsed_time(ev)

        phases = dict(sent=[ms(e) for e in self.sent], received=[ms(e) for e in x.ready.values()])
        if early:
            phases.update(hot_compute=ms(self.written), hot_post=ms(self.posted))
        if actual != "drain":
            phases.update(front=ms(self.front), joined=ms(self.end))
        diag = dict(
            warm=warm,
            rule=actual,
            gate=gate,
            counts=steps,
            ms=times,
            phases=phases,
            sha=fingerprint(result),
        )
        if detail is not None:
            diag["path"] = [t.tolist() for t in detail]
        # Restore all displaced lanes into their old slots and advance them.
        self.restore_a(self.saved)
        diag["outgoing_sha"] = self.probe()
        assert diag["outgoing_sha"] == self.reference
        return diag, result


def run(cache, args):
    cases = load_cases(args)
    w = Exchange(cache, args, cases)
    data = dict(
        config=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        deterministic=True,
        bytes_per_token=w.copy.stride,
        groups=w.copy.groups,
        capacity=w.cap,
        hot_capacity=w.hcap,
        arena=w.total,
        cases=[],
    )
    rng = random.Random(args.seed)
    methods = args.methods.split(",")
    for idx, (a, b, h) in enumerate(cases):
        w.make(a, b, h)
        results = {k: [] for k in methods}
        order = []
        seen = {}
        for j in range(args.pairs):
            if j % 2 == 0:
                rng.shuffle(methods)
            else:
                methods.reverse()
            order.append(list(methods))
            for key in methods:
                record, ledger = w.serve(key)
                results[key].append(record)
                seen[record["sha"]] = ledger
        # Check the last snapshot byte-for-byte as well as the per-run probe.
        identical = torch.equal(
            w.initial[:, : w.a].view(torch.uint8), w.saved[:, : w.a].view(torch.uint8)
        )
        assert identical
        errors = {}
        for sig, ledger in seen.items():
            w.lengths = w.inlen
            w.bind()
            reviewer = FirstBlock(
                cache, w.rows, b + h, SimpleNamespace(tokens=args.prior + args.tokens)
            )
            errors[sig] = reviewer.check([x + y for x, y in zip(w.prefix, ledger, strict=True)])
        data["cases"].append(
            dict(
                index=idx,
                old=w.outlen[:4],
                new=w.inlen[:4],
                hot=w.inlen[4:],
                input_sha=fingerprint(a + b + h),
                anchor_sha=fingerprint(w.prefix),
                outgoing_sha=w.reference,
                snapshot_equal=identical,
                results=results,
                order=order,
                disagreements=errors,
            )
        )
        print(
            "HANDOFF",
            idx,
            w.a,
            w.b,
            [(k, v[0]["warm"], round(v[0]["ms"][v[0]["warm"]])) for k, v in results.items()],
            "outputs",
            len(seen),
            "errors",
            sum(map(len, errors.values())),
            flush=True,
        )
        Path(args.output + ".part").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    Path(args.output).write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--outgoing", default="math500")
    p.add_argument("--incoming", default="math500")
    p.add_argument("--hot", default="humaneval")
    p.add_argument("--start", type=int, default=60)
    p.add_argument("--groups", type=int, default=3)
    p.add_argument("--prior", type=int, default=16)
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--seed", type=int, default=842)
    p.add_argument("--methods", default="serial,drain,0-one,1-one,2-one,1-two,1-thin")
    p.add_argument("--post-after", type=int, default=13, choices=range(32))
    p.add_argument("--output", required=True)
    args = p.parse_args()
    assert (
        os.environ.get("RECLAIM_DETERMINISTIC") == "1"
        and 48 <= args.tokens <= 64
        and 1 <= args.prior <= 64
    )
    launch(lambda cache: run(cache, args))
