"""Two-stage, movable prefill frontier for the Huginn LoopMax runtime.

B's R8 and R32 prefix lengths can differ between two consecutive rounds.
The target always commits from R32. This is a forced-length greedy microbenchmark.
"""

import json
import hashlib
import random
from pathlib import Path
from statistics import median

import torch
from harness import launch
from pair import Pair, encode, arguments


def share_slack(widths, count):
    """Water-fill the last few free rows, without any lane exceeding 16."""
    extra = count - widths.sum()
    room = 16 - widths
    # Fill in layer order across the lanes rather than giving all rows to lane 0.
    slots = torch.arange(16, device=widths.device)[:, None] < room
    rank = slots.flatten().int().cumsum(0).view_as(slots)
    return widths + (slots & (rank <= extra)).sum(0, dtype=torch.int32)


def frontier(plan, n, p, total, first):
    if plan == "move":
        # One-step estimate: 9 retained rows/lane next round, no future trace.
        # Limit work on the first deep stage to the estimated per-round budget.
        target = 9 * n + p // 2
        return min(first, max(16, ((target - total + 8) // 16) * 16))
    if plan == "delay":
        return first // 2
    return first


class Pipeline:
    def __init__(self, pair):
        self.pair = pair
        rt = self.rt = pair.rt
        n, p = self.n, self.p = pair.n, pair.p
        self.ids = torch.empty(n * 16 + p, device=rt.device, dtype=torch.long)
        self.ids[n * 16 :] = pair.b
        self.state = torch.empty(
            (n * 16 + p, rt.target.model.stage_width), device=rt.device, dtype=torch.bfloat16
        )
        self.rows = rt._tensor(pair.rows)
        self.anchors = pair.anchor.clone()
        self.prefix = pair.initial.clone()
        self.keep = torch.full((n,), 16, device=rt.device, dtype=torch.int32)
        self.count = torch.empty((), device=rt.device, dtype=torch.int32)
        self.fronts, self.deeps = {}, {}
        self.pool = torch.cuda.graph_pool_handle()
        self.margin = torch.tensor(0, device=rt.device, dtype=torch.int32)
        self.offset = torch.tensor(0, device=rt.device, dtype=torch.int32)

    def front(self, start, stop, gate):
        from loopmax.sglang.runtime.packed import Stage
        from loopmax.sglang.runtime.rounds import capture

        key = (start, stop, gate)
        if key in self.fronts:
            return self.fronts[key]
        rt, n = self.rt, self.n
        a = n * 16
        s = Stage(rt, [16] * n + [stop - start])
        s.rows.copy_(self.rows)
        s.prefix[n] = start

        def body():
            s.batch.input_ids[a:].copy_(self.ids[a + start : a + stop])
            s.prefix[:n].copy_(self.prefix)
            s.bind()
            ids = s.batch.input_ids
            with s.active():
                draft = rt.drafter.propose_blocks(
                    self.anchors, s.pages[:n], self.prefix, self.prefix
                )
                block = ids[:a].view(n, 16)
                block[:, 0].copy_(self.anchors)
                block[:, 1:].copy_(draft)
                h, _ = rt.forward_stage(s.batch, None, False)
                # Private persistent storage across graphs and rounds. No stale suffix reads.
                self.ids[:a].copy_(ids[:a])
                self.state[:a].copy_(h[:a])
                self.state[a + start : a + stop].copy_(h[a:])
                if gate:
                    pred = rt.project_rows(s.batch, ids[:a], h[:a]).view(n, 16)[:, :15]
                    m = (pred == draft).int().cumprod(1).sum(1, dtype=torch.int32)
                    self.keep.copy_((m + 1 + self.margin).clamp(max=16))
                    self.count.copy_(self.keep.sum())

        graph, _ = capture(rt, body, self.pool)
        self.fronts[key] = (graph, s)
        return graph, s

    def deep(self, count, width):
        from loopmax.sglang.runtime.packed import Stage, verify_packed
        from loopmax.sglang.runtime.rounds import capture

        key = (count, width)
        if key in self.deeps:
            return self.deeps[key]
        n, rt = self.n, self.rt
        assert n <= count <= 16 * n and width >= 1
        q, r = divmod(count, n)
        s = Stage(rt, [q + int(i < r) for i in range(n)] + [width], max_width=max(16, width))
        s.rows.copy_(self.rows)
        index = torch.arange(count, device=rt.device)
        bindex = torch.arange(width, device=rt.device) + 16 * n

        def body():
            s.prefix[:n].copy_(self.prefix)
            s.prefix[n].copy_(self.offset)
            if count == 16 * n:
                s.widths[:n].fill_(16)
                source = index
            else:
                s.widths[:n].copy_(share_slack(self.keep, count))
                s.set_widths()
                owner = torch.searchsorted(s.cu[1:n], index.int(), right=True)
                source = index + 16 * owner - s.cu[owner]
            s.bind()
            source = torch.cat((source, bindex + self.offset))
            ids = s.batch.input_ids
            ids.copy_(self.ids.index_select(0, source))
            h = self.state.index_select(0, source)
            with s.active():
                final, _ = rt.forward_stage(s.batch, h, False)
                # The last B row has a projection even on an incomplete prefix.
                indices = torch.cat((index, index[:1] + count + width - 1))
                pred = rt.project_rows(s.batch, ids[indices], final[indices])
                out = verify_packed(
                    ids[:count],
                    pred[:count],
                    s.cu[:n],
                    s.widths[:n],
                    None,
                    self.anchors,
                    self.prefix,
                    16,
                )
                return (*out, pred[-1:])

        graph, out = capture(rt, body, self.pool)
        # Capture records addresses, not references to external gather tensors.
        s.gather_inputs = (index, bindex)
        self.deeps[key] = (graph, out, s)
        return graph, out, s

    def execute(self, plan, first, margin):
        n, p = self.n, self.p
        gate = margin >= 0
        self.margin.fill_(margin)
        self.prefix.copy_(self.pair.initial)
        self.anchors.copy_(self.pair.anchor)
        progress = 0
        outs = []
        decisions = []
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        events[0].record()
        for j, (start, stop) in enumerate(((0, first), (first, p))):
            self.front(start, stop, gate)[0].replay()
            # Include the actual metadata synchronization in measured time.
            rows = int(self.count) if gate else n * 16
            count = min(n * 16, ((rows + 31) // 32) * 32)
            end = p if j else frontier(plan, n, p, count, first)
            assert progress < end <= stop
            self.offset.fill_(progress)
            new = (count, end - progress) not in self.deeps
            graph, out, s = self.deep(count, end - progress)
            if new:
                w = s.widths[:n].tolist()
                assert sum(w) == count and min(w) >= 1 and max(w) <= 16, (count, w)
            graph.replay()
            saved = tuple(t.clone() for t in out)
            outs.append(saved)
            self.anchors.copy_(saved[2])
            self.prefix.copy_(saved[3])
            decisions.append((rows, count, end - progress))
            progress = end
            events[j + 1].record()
        events[-1].synchronize()
        ms = [events[i].elapsed_time(events[i + 1]) for i in range(2)]
        b = outs[-1][4].item()
        # One untimed continuation to test page ownership for both requests.
        probe = self.pair.probe
        probe.visible[:n].copy_(self.prefix)
        probe.anchors[:n].copy_(self.anchors)
        probe.anchors[n] = b
        probe.front.replay()
        graph, out = probe.finishes[0]
        graph.replay()
        return ms, (encode(outs[0], n), encode(outs[1], n), b, encode(out, n + 1)), decisions


def check(reference, out, first):
    def flatten(v):
        return [a + b + c for a, b, c in zip(v[0], v[1], v[3])]

    def common(u, v):
        length = min(len(u), len(v))
        return length > 0 and u[:length] == v[:length]

    deltas = [
        len(c) + len(d) - len(a) - len(b)
        for a, b, c, d in zip(reference[0], reference[1], out[0], out[1])
    ]
    return dict(
        first=first == reference[2] == out[2],
        next_B=reference[3][-1] == out[3][-1],
        common_A=all(common(u, v) for u, v in zip(flatten(reference), flatten(out))),
        equal_A=reference[:2] == out[:2],
        next_A=reference[3][:-1] == out[3][:-1],
        deficit=sum(max(-x, 0) for x in deltas),
        surplus=sum(max(x, 0) for x in deltas),
    )


def run(cache, args):
    pair = Pair(cache, args)
    reference = pair.run("fine", 160)[1]
    pipe = Pipeline(pair)
    plans = {
        "full": ("align", 160, -1),
        "only_delay": ("delay", 160, -1),
        "keep4": ("align", 160, 4),
        "keep2": ("align", 160, 2),
        "move4": ("move", 160, 4),
        "move2": ("move", 160, 2),
        "move0": ("move", 160, 0),
        "delay2": ("delay", 160, 2),
        "align80": ("align", 80, 2),
        "align128": ("align", 128, 2),
    }
    results = {}
    for key, plan in plans.items():
        _, out, dec = pipe.execute(*plan)
        checks = check(reference, out, pair.first)
        print("PLAN", key, dec, checks, flush=True)
        results[key] = dict(plan=plan, decisions=dec, checks=checks, ms=[])
    counts = (len(pipe.fronts), len(pipe.deeps))
    order = list(plans)
    rng = random.Random(599)
    for rep in range(args.pairs):
        rng.shuffle(order)
        for key in order:
            ms, out, dec = pipe.execute(*plans[key])
            assert check(reference, out, pair.first) == results[key]["checks"]
            assert dec == results[key]["decisions"]
            assert counts == (len(pipe.fronts), len(pipe.deeps))
            results[key]["ms"].append(ms)
    for key, item in results.items():
        print(
            "TOTAL",
            key,
            round(median(map(sum, item["ms"])), 2),
            round(median(map(max, item["ms"])), 2),
            item["checks"]["deficit"],
            flush=True,
        )
    payload = dict(
        config=vars(args),
        sha256=pair.sig,
        contexts=pair.lengths,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        reference_commits=[sum(map(len, a)) for a in reference[:2]],
        reference_sha256=hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
        graph_counts=counts,
        results=results,
    )
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    args = arguments()
    assert args.active >= 2 and args.prompt > 160
    launch(lambda cache: run(cache, args))
