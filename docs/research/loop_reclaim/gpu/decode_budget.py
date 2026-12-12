"""Two independent fixed token budgets, allocated on-device before R8 and R32.

Every policy commits only full-depth predictions, then retires completed
requests through the stock one-block LoopMax path. No timing by row proxy.
"""

import argparse
import json
import os
from pathlib import Path
import random
import time
from statistics import median

import torch
from torch.nn import functional as F
from boundary import panel
from harness import allocate, prefill, launch
from matched import Work, fingerprint
from pair import encode


def widths(cost, available, budget):
    # Marginal costs strictly increase along each lane. Top-k can therefore
    # select a prefix of the 15 optional rows in each lane, plus 1 mandatory.
    lanes = cost.shape[0]
    candidates = cost.masked_fill(~available, float("inf")).reshape(-1)
    chosen = candidates.topk(budget - lanes, largest=False, sorted=False).indices
    use = torch.zeros_like(candidates, dtype=torch.int32).scatter_(0, chosen, 1)
    return use.view(lanes, 15).sum(1, dtype=torch.int32) + 1


def score_draft(dr, pages, anchors, visible):
    """Full 16-position bidirectional draft and causal prefix risk at R0."""
    n = anchors.numel()
    x = torch.zeros((n, 16), device=anchors.device, dtype=torch.long)
    x[:, 0].copy_(anchors)
    h = dr._hidden(x, pages, visible, visible)
    rows = h.view(n, 16, -1)[:, 1:].reshape(15 * n, -1)
    logits = F.linear(rows, dr.model.post_executor.lm_head.weight[: dr.model.config.vocab_size])
    draft = logits.argmax(-1).view(n, 15)
    peak = logits.gather(1, draft.reshape(-1, 1)).flatten().float()
    costs = (torch.logsumexp(logits.float(), 1) - peak).view(n, 15)
    risk = (costs + 0.05).cumsum(1)
    return draft, risk


class Budget(Work):
    def __init__(self, cache, args):
        self.rt = rt = cache.runtime
        self.cache = cache
        self.n = n = args.batch
        self.limit = args.tokens
        self.sustain = args.sustain
        self.remaining = torch.full((n,), 16, dtype=torch.int32, device=rt.device)
        _, _, seqs, _ = panel(args)[0]
        self.sig = fingerprint(seqs)
        self.lengths = list(map(len, seqs))
        layout = [k + args.tokens + 16 for k in self.lengths]
        assert sum(layout) <= 15200 and max(layout) <= 4096
        self.rows = rows = allocate(rt, layout)
        a = [rt._tensor(q) for q in seqs]
        self.initial = rt._tensor(self.lengths, torch.int32)
        self.anchor = torch.cat(
            [prefill(rt, rows[i : i + 4], a[i : i + 4]) for i in range(0, n, 4)]
        )
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.visible = self.initial.clone()
        self.anchors = self.anchor.clone()
        self.native = cache._entry(n, 0, 8)
        self.native.rows.copy_(rt._tensor(self.rows))
        self.native.limit.fill_(16)

    def capture(self, key, *, live_rows=None, serving=False):
        from loopmax.sglang.runtime.packed import Stage, verify_packed
        from loopmax.sglang.runtime.rounds import capture

        self.visible.copy_(self.initial)
        self.anchors.copy_(self.anchor)
        self.remaining.fill_(16)
        method, f, d = key.split("-")
        f, d = int(f), int(d)
        n, rt = self.n, self.rt
        assert n < d <= f <= n * 16
        assert method in ("flat", "draft", "late", "dual", "match", "defer")
        assert method not in ("flat", "draft") or d == f
        assert method not in ("late", "match", "defer") or f == n * 16

        def even(b):
            q, r = divmod(b, n)
            return [q + int(i < r) for i in range(n)]

        front = Stage(rt, even(f), max_width=16)
        deep = Stage(rt, even(d), max_width=16)
        front.rows.copy_(rt._tensor(self.rows))
        deep.rows.copy_(front.rows)
        offsets = torch.arange(15, device=rt.device)[None, :]
        ranks = torch.arange(n, device=rt.device)[:, None]
        valid = torch.ones((n, 15), dtype=torch.bool, device=rt.device)
        fixed = rt._tensor(even(f), torch.int32)
        fi = torch.arange(f, device=rt.device)
        di = torch.arange(d, device=rt.device)

        def bind(s, w):
            s.widths.copy_(w)
            s.set_widths()
            s.prefix.copy_(self.visible)
            s.bind()

        def source(s, i, starts):
            lane = torch.searchsorted(s.cu[1:n], i.int(), right=True)
            return i + starts[lane] - s.cu[lane]

        def body():
            if live_rows is not None:
                front.rows.copy_(live_rows)
                deep.rows.copy_(live_rows)
            pages = rt.table.index_select(0, front.rows)
            # Extra positions past a request's output limit are cheap to ignore
            # only if no other request still wants them. Keep the same graph
            # addresses as requests finish, with one private anchor per lane.
            if self.sustain:
                idle = (offsets + 1 >= self.remaining[:, None]).float() * 10000.0
            if method in ("draft", "dual", "defer"):
                draft, risk = score_draft(rt.drafter, pages, self.anchors, self.visible)
                # The deferred control makes exactly the same choice as draft.
                # Only its physical removal point moves from R0 to R8.
                choose = d if method == "defer" else f
                chosen = widths(risk + idle if self.sustain else risk, valid, choose)
                w = fixed if method == "defer" else chosen
            else:
                draft = rt.drafter.propose_blocks(self.anchors, pages, self.visible, self.visible)
                w = fixed
            bind(front, w)
            flat = torch.cat((self.anchors[:, None], draft), 1).flatten()
            packed = front.batch.input_ids
            packed.copy_(flat.index_select(0, source(front, fi, ranks[:, 0] * 16)))
            with front.active():
                state, _ = rt.forward_stage(front.batch, None, False)
                if method == "defer":
                    dw = chosen
                elif d < f:
                    guesses = rt.project_rows(front.batch, packed, state)
                    where = front.cu[:n, None] + offsets
                    agrees = guesses[where.clamp(max=f - 1)] == draft
                    present = offsets + 1 < w[:, None]
                    # Every extra disagreement raises the cost of later rows.
                    if method == "match":
                        penalty = 1 - agrees.float().cumprod(1)
                    else:
                        penalty = (~agrees).float().cumsum(1)
                    cost = penalty + 0.0625 * offsets
                    if method == "dual":
                        cost = cost + 0.15 * risk
                    dw = widths(cost + idle if self.sustain else cost, present, d)
                else:
                    dw = w
            bind(deep, dw)
            src = source(deep, di, front.cu[:n])
            ids = deep.batch.input_ids
            ids.copy_(packed.index_select(0, src))
            with deep.active():
                _, pred = rt.forward_stage(deep.batch, state.index_select(0, src), True)
                limits = dw if live_rows is None else torch.minimum(dw, self.remaining)
                out = verify_packed(
                    ids, pred, deep.cu[:n], limits, None, self.anchors, self.visible, 16
                )
            if serving:
                return (*out, limits - 1)
            return (*out, w, dw)

        graph, outs = capture(rt, body, self.pool)
        self.graphs[key] = (graph, outs, body)

    def serve(self, key, rounds):
        native = key == "native"
        if native:
            u = self.native
            u.limit.fill_(16)
            u.rows.copy_(self.rt._tensor(self.rows))
            visible, anchors = u.visible, u.anchors
            graph, outputs = u.finishes[0]
        else:
            visible, anchors = self.visible, self.anchors
            graph, outputs, _ = self.graphs[key]
        anchors.copy_(self.anchor)
        visible.copy_(self.initial)
        self.remaining.fill_(16)
        ledger = [[] for _ in range(self.n)]
        diagnostics = []
        stamps = []
        saved = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(rounds):
            if native:
                u.front.replay()
            graph.replay()
            anchors.copy_(outputs[2])
            visible.copy_(outputs[3])
            if not native:
                saved.append((outputs[4].clone(), outputs[5].clone()))
            chunks = encode(outputs, self.n)
            for result, chunk in zip(ledger, chunks):
                result.extend(chunk)
            stamps.append(1000 * (time.perf_counter() - start))
            diagnostics.append(list(map(len, chunks)))
        tail = []
        if not native and self.sustain:
            while True:
                rem = [self.limit - len(x) for x in ledger]
                live = sum(k > 0 for k in rem)
                if live <= 16:
                    break
                tail.append(live)
                self.remaining.copy_(self.rt._tensor(rem, torch.int32))
                # Completed lanes continue on private scratch without advancing.
                # Keep the last committed position as the anchor.
                visible.copy_(
                    self.rt._tensor([k + len(x) for k, x in zip(self.lengths, ledger)], torch.int32)
                )
                anchors.copy_(self.rt._tensor([x[-1] for x in ledger]))
                graph.replay()
                saved.append((outputs[4].clone(), outputs[5].clone()))
                chunks = encode(outputs, self.n)
                counts = []
                for result, chunk, r in zip(ledger, chunks, rem):
                    result.extend(chunk[:r])
                    counts.append(min(len(chunk), r))
                stamps.append(1000 * (time.perf_counter() - start))
                diagnostics.append(counts)
        previous = list(map(len, ledger))
        for live in self.tail(ledger):
            stamps.append(1000 * (time.perf_counter() - start))
            tail.append(live)
            counts = list(map(len, ledger))
            diagnostics.append([a - b for a, b in zip(counts, previous)])
            previous = counts
        assert all(len(x) == self.limit for x in ledger)
        budgets = [[a.tolist(), b.tolist()] for a, b in saved]
        return (
            stamps,
            dict(counts=diagnostics, widths=budgets, tail=tail, sha=fingerprint(ledger)),
            ledger,
        )


def run(cache, args):
    test = Budget(cache, args)
    methods = args.methods.split(",")
    seen = {}
    results = {}
    for key in methods:
        if key != "native":
            test.capture(key)
        _, diag, ledger = test.serve(key, args.rounds)
        sig = diag["sha"]
        if sig not in seen:
            seen[sig] = test.verify(ledger)
        print(
            "WARM",
            key,
            sig[:10],
            len(seen[sig]),
            len(diag["tail"]),
            sum(map(sum, diag["counts"][: args.rounds])),
            flush=True,
        )
        results[key] = dict(**diag, ms=[])
    rng = random.Random(8301)
    graphs = len(cache.graphs)
    for i in range(args.pairs):
        rng.shuffle(methods)
        for key in methods:
            stamps, diag, _ = test.serve(key, args.rounds)
            assert all(diag[k] == results[key][k] for k in diag)
            assert len(cache.graphs) == graphs
            results[key]["ms"].append(stamps)
        print("REP", i + 1, flush=True)
    for key, v in results.items():
        print(
            "BUDGET",
            key,
            round(median(t[args.rounds - 1] for t in v["ms"]), 1),
            round(median(t[-1] for t in v["ms"]), 1),
            flush=True,
        )
    data = dict(
        config=vars(args),
        input_sha=test.sig,
        lengths=test.lengths,
        deterministic=True,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        target_disagreements=seen,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        results=results,
    )
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--datasets", default="gsm8k")
    p.add_argument("--template", choices=("loopmax", "cohort"), default="loopmax")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--tokens", type=int, default=160)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument(
        "--methods",
        default="native,flat-256-256,draft-256-256,late-320-256,late-320-192,dual-256-192",
    )
    p.add_argument("--sustain", action="store_true")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    args.groups = 1
    assert args.tokens >= args.rounds * 16 and "," not in args.datasets
    assert os.environ.get("RECLAIM_DETERMINISTIC") == "1"
    launch(lambda cache: run(cache, args))
