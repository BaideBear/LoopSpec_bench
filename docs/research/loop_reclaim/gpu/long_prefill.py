"""GPU-side, fixed-total-row late binding for a long prefill alongside decoding."""

import argparse
import json
import os
import random
import time
from pathlib import Path
from statistics import median

import torch

from harness import ROOT, MODEL, launch, allocate, prefill
from matched import Work, fingerprint
from pair import encode
from pipeline import Pipeline


def geometry(n, tile, rounds, lead, step):
    # Same total prompt. Shift a small part of the last chunk to the start.
    if not 0 <= lead < tile or not 0 <= step < rounds:
        raise ValueError("invalid reserve")
    return tile + lead * (int(step == 0) - int(step == rounds - 1))


def make_inputs(rt, args):
    from loopmax.evaluation.tasks import INSTRUCTION, _fewshot
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    data = json.loads((ROOT / "runtime/data/loopspec_bench/cohort.json").read_text())["records"]
    gsm = [x for x in data if x["dataset"] == "gsm8k"]
    demos = [f"Q: {x['question']}\nA: {x['target']}" for x in _fewshot()["gsm8k"]]

    def prompt(row):
        q = row.get("question") or row["prompt"]
        text = "\n\n".join(demos + [f"Q: {q}{INSTRUCTION}\nA:"])
        return tok.encode(text, add_special_tokens=False).ids

    a = [prompt(row) for row in gsm[args.offset : args.offset + args.active]]
    # B is a long prompt assembled from distinct, later GSM8K questions.
    pool = gsm[args.offset + args.active :] + gsm[: args.offset]
    b = sum([prompt(row) for row in pool], [])[: args.tile * args.rounds]
    assert len(b) == args.tile * args.rounds and len(a) == args.active
    return [rt._tensor(x) for x in a], rt._tensor(b), fingerprint([a, b])


class LongWork(Work):
    def __init__(self, cache, args):
        self.rt = rt = cache.runtime
        self.n = n = args.active
        a, self.b, self.sig = make_inputs(rt, args)
        self.p = self.b.numel()
        self.limit = 16 * args.rounds
        self.lengths = [len(t) for t in a]
        self.rows = rows = allocate(rt, [k + self.limit + 16 for k in self.lengths] + [self.p + 16])
        self.initial = rt._tensor(self.lengths, torch.int32)
        self.anchor = torch.cat(
            [prefill(rt, rows[i : i + min(4, n - i)], a[i : i + 4]) for i in range(0, n, 4)]
        )
        self.ref = prefill(rt, rows[-1:], [self.b]).item()
        self.pipe = Unified(self)

    def validate(self, ledger):
        # Parallel R32 teacher forcing over each produced sequence.
        from loopmax.sglang.runtime.packed import Stage

        rt = self.rt
        result = []
        for i in range(0, self.n, 4):
            part = ledger[i : i + 4]
            s = Stage(rt, list(map(len, part)))
            s.rows.copy_(rt._tensor(self.rows[i : i + len(part)]))
            s.prefix.copy_(self.initial[i : i + len(part)])
            inputs = [self.anchor[i + j].view(1) for j in range(len(part))]
            ids = torch.cat([torch.cat((x, rt._tensor(y[:-1]))) for x, y in zip(inputs, part)])
            s.batch.input_ids.copy_(ids)
            s.bind()
            with s.active():
                h, _ = rt.forward_stage(s.batch, None, False)
                _, pred = rt.forward_stage(s.batch, h, True)
            for j, (v, y) in enumerate(zip(pred.split(list(map(len, part))), part)):
                result.extend((i + j, k) for k, (p, t) in enumerate(zip(v.tolist(), y)) if p != t)
        return result


class Unified(Pipeline):
    """Phase A admits a known number of prompt rows. Phase B consumes a variable
    prefix of those rows. One captured phase B per total row budget, not per split.
    """

    def __init__(self, work):
        super().__init__(work)
        self.ready = torch.zeros_like(self.offset)
        self.start = torch.zeros_like(self.offset)
        self.margin.fill_(2)

    def shallow(self, width):
        from loopmax.sglang.runtime.packed import Stage
        from loopmax.sglang.runtime.rounds import capture

        if width in self.fronts:
            return self.fronts[width][0]
        rt, n = self.rt, self.n
        a = 16 * n
        s = Stage(rt, [16] * n + [width])
        s.rows.copy_(self.rows)
        idx = torch.arange(width, device=rt.device) + a

        def body():
            s.prefix[:n].copy_(self.prefix)
            s.prefix[n].copy_(self.start)
            s.bind()
            ids = s.batch.input_ids
            loc = idx + self.start
            ids[a:].copy_(self.ids.index_select(0, loc))
            with s.active():
                draft = rt.drafter.propose_blocks(
                    self.anchors, s.pages[:n], self.prefix, self.prefix
                )
                ids[:a].view(n, 16)[:, 0].copy_(self.anchors)
                ids[:a].view(n, 16)[:, 1:].copy_(draft)
                h, _ = rt.forward_stage(s.batch, None, False)
                self.ids[:a].copy_(ids[:a])
                self.state[:a].copy_(h[:a])
                self.state.index_copy_(0, loc, h[a:])
                pred = rt.project_rows(s.batch, ids[:a], h[:a]).view(n, 16)[:, :15]
                m = (pred == draft).int().cumprod(1).sum(1, dtype=torch.int32)
                self.keep.copy_((m + 1 + self.margin).clamp(max=16))
                self.count.copy_(self.keep.sum())

        graph, _ = capture(rt, body, self.pool)
        self.fronts[width] = (graph, s, idx)
        return graph

    def finish(self, cap):
        from loopmax.sglang.runtime.packed import Stage, verify_packed
        from loopmax.sglang.runtime.rounds import capture

        if cap in self.deeps:
            return self.deeps[cap][:2]
        rt, n = self.rt, self.n
        a = 16 * n
        assert cap > a and cap < rt.context
        # One additional filler sequence always has at least one row.
        s = Stage(rt, [16] * n + [cap - a, 1], max_width=cap)
        s.rows[: n + 1].copy_(self.rows)
        idx = torch.arange(cap + 1, device=rt.device)

        def body():
            # GPU-side choice, performed inside a single deep verification graph.
            used = self.count
            k = torch.minimum(self.ready - self.offset, cap - used)
            s.widths[:n].copy_(self.keep)
            s.widths[n].copy_(k)
            s.widths[n + 1].copy_(cap + 1 - used - k)
            s.prefix[:n].copy_(self.prefix)
            s.prefix[n].copy_(self.offset)
            s.set_widths()
            s.bind()
            owner = torch.searchsorted(s.cu[1:n], idx.int(), right=True)
            src = idx + 16 * owner - s.cu[owner]
            src = torch.where(
                idx < used, src, torch.where(idx < used + k, a + self.offset + idx - used, 0)
            )
            ids = s.batch.input_ids
            ids.copy_(self.ids.index_select(0, src))
            h = self.state.index_select(0, src)
            with s.active():
                final, _ = rt.forward_stage(s.batch, h, False)
                # Same LM head budget for every method. Extra predictions ignored.
                pick = torch.cat((idx[:a], (used + k - 1).long().reshape(1)))
                pred = rt.project_rows(s.batch, ids[pick], final[pick])
                out = verify_packed(
                    ids[:a], pred[:a], s.cu[:n], s.widths[:n], None, self.anchors, self.prefix, 16
                )
                return (*out, pred[-1:], self.offset + k, used.clone())

        graph, out = capture(rt, body, self.pool)
        self.deeps[cap] = (graph, out, s, idx)
        return graph, out

    def serve(self, args, name, lead, budget):
        self.prefix.copy_(self.pair.initial)
        self.anchors.copy_(self.pair.anchor)
        self.offset.zero_()
        n = self.n
        events = [torch.cuda.Event(enable_timing=True) for _ in range(args.rounds + 1)]
        saved = []
        caps = []
        caps_ready = []
        ready = 0
        last = None
        torch.cuda.synchronize()
        begin = time.perf_counter()
        events[0].record()
        for j in range(args.rounds):
            width = geometry(n, args.tile, args.rounds, lead, j)
            if name in {"previous", "physical_previous"}:
                # Choose before this round's shallow pass. Retain space for
                # the next chunks and bound deviations from an even split.
                future = args.rounds - j - 1
                left = self.p - ready
                guess = width if last is None else 32 * ((args.cap - last) // 32)
                low = max(1, args.tile - 64, left - (args.tile + 64) * future)
                high = min(args.tile + 64, left - max(1, args.tile - 64) * future)
                if args.knee:
                    limit = max(args.tile, 512 - 16 * n)
                    low = max(low, left - limit * future)
                    high = min(high, limit)
                width = max(low, min(high, guess))
            if name in {"physical_spread", "physical_frontload"}:
                # Bank shallow state gradually. Bound shallow matrix size too.
                extra = min(args.lead, (args.rounds - 1) * max(0, 512 - 16 * n - args.tile))
                bump = max(0, 512 - 16 * n - args.tile)
                if j == args.rounds - 1:
                    width -= extra
                else:
                    width += min(bump, max(0, extra - bump * j))
            if name in {"physical_buffer", "physical_burst"}:
                # Move one 32-row tile from the last (deep-critical) step to
                # the first shallow pass. The remaining shallow steps go to 512.
                early = 512 - 16 * n
                width = (
                    early + 32 if j == 0 else (self.p - ready if j == args.rounds - 1 else early)
                )
                assert 0 < width < self.rt.context
            if name.startswith("physical_oracle"):
                width = self.oracle[name][j]
            self.start.fill_(ready)
            ready += width
            caps_ready.append(width)
            self.ready.fill_(ready)
            self.shallow(width).replay()
            if budget is None or j + 1 == args.rounds:
                # Aligned baseline uses the smallest available graph to finish
                # its exact chunk. All methods must finish B on the last step.
                required = int(self.count + self.ready - self.offset)
                if name in {"previous", "physical_previous"}:
                    last = required - width
                cap = max(16 * n + 1, ((required + 31) // 32) * 32)
                if name.startswith("physical"):
                    # Include the filler in the actual GEMM bucket.
                    cap = max(16 * n + 1, ((required + 32) // 32) * 32 - 1)
            else:
                cap = budget
            caps.append(cap)
            graph, out = self.finish(cap)
            graph.replay()
            step = tuple(t.clone() for t in out)
            self.anchors.copy_(step[2])
            self.prefix.copy_(step[3])
            self.offset.copy_(step[5])
            saved.append(step)
            events[j + 1].record()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - begin) * 1000
        ms = [x.elapsed_time(y) for x, y in zip(events, events[1:])]
        end = ready = 0
        decisions = []
        ledger = [[] for _ in range(n)]
        for j, step in enumerate(saved):
            a = int(step[6])
            b = int(step[5])
            ready += caps_ready[j]
            assert end < b <= ready and a + b - end <= caps[j]
            if budget is None:
                assert b == ready
            chunks = encode(step, n)
            for v, chunk in zip(ledger, chunks):
                v.extend(chunk)
            decisions.append(
                dict(
                    cap=caps[j],
                    verify=a,
                    prefill=b - end,
                    ready=ready,
                    done=b,
                    commit=sum(map(len, chunks)),
                )
            )
            end = b
        assert end == self.p
        token = saved[-1][4].item()
        return (
            dict(wall_ms=elapsed, ms=ms),
            dict(
                decisions=decisions,
                first_matches=token == self.pair.ref,
                sha=fingerprint([ledger, token]),
                committed=sum(map(len, ledger)),
            ),
            ledger,
        )


def run(cache, args):
    work = LongWork(cache, args)
    pipe = work.pipe
    plans = {
        "aligned": (0, None),
        "cap_only": (0, args.cap),
        "ahead": (args.lead, args.cap),
        "wide": (args.lead, args.cap + 32),
    }
    if args.compare_previous:
        plans["previous"] = (0, None)
    if args.physical:
        plans.update(
            physical=(0, None), physical_previous=(0, None), physical_cap=(0, args.cap + 31)
        )
        del plans["wide"]
    if args.knee:
        plans = {
            "physical": (0, None),
            "physical_previous": (0, None),
            "physical_frontload": (0, None),
            "physical_late": (0, args.cap),
            "physical_spread": (0, args.cap),
        }
    if args.oracle:
        plans = {
            "physical": (0, None),
            "physical_previous": (0, None),
            "physical_late": (0, args.cap),
        }
        if args.max_ready:
            # Fill the available shallow capacity as soon as possible.
            # With T=12 and 223 rows per step, the first 11 chunks are
            # exactly 224 rows, the final one is 212 rows.
            assert args.lead == (args.rounds - 1) * (512 - 16 * args.active - args.tile)
            plans["physical_frontload"] = (0, None)
            plans["physical_spread"] = (0, args.cap)
            del plans["physical_previous"]
        if args.buffer:
            plans = {
                "physical": (0, None),
                "physical_spread": (0, args.cap),
                "physical_burst": (0, None),
                "physical_buffer": (0, args.cap),
            }
        # A preliminary run supplies future A counts to the two baselines only.
        from oracle import oracle_chunks

        _, cal, _ = pipe.serve(args, "physical", 0, None)
        v = [x["verify"] for x in cal["decisions"]]
        pipe.oracle = {}
        for dim in ("deep", "front"):
            chunks = oracle_chunks(v, work.p, 512 - 16 * work.n, args.cap, dim)
            if chunks is not None:
                label = "physical_oracle_" + dim
                pipe.oracle[label] = chunks
                plans[label] = (0, None)
    results = {}
    seen = {}
    for key, (lead, cap) in plans.items():
        _, diag, ledger = pipe.serve(args, key, lead, cap)
        if diag["sha"] not in seen:
            seen[diag["sha"]] = work.validate(ledger)
        errs = seen[diag["sha"]]
        results[key] = dict(
            plan=[lead, cap], diagnostics=diag, target_disagreements=errs, samples=[]
        )
        print(
            "WARM",
            key,
            diag["sha"][:12],
            diag["first_matches"],
            len(errs),
            diag["committed"],
            [r["cap"] for r in diag["decisions"]],
            flush=True,
        )
    rng = random.Random(537)
    order = list(plans)
    shapes = (len(pipe.fronts), len(pipe.deeps))
    for rep in range(args.pairs):
        rng.shuffle(order)
        for key in order:
            timing, diag, _ = pipe.serve(args, key, *plans[key])
            assert diag == results[key]["diagnostics"]
            assert shapes == (len(pipe.fronts), len(pipe.deeps))
            results[key]["samples"].append(timing)
        print("REPEAT", rep + 1, flush=True)
    for key, item in results.items():
        samples = item["samples"]
        print(
            "LONG",
            key,
            round(median(s["wall_ms"] for s in samples), 2),
            round(median(max(s["ms"]) for s in samples), 2),
            flush=True,
        )
    payload = dict(
        config=vars(args),
        sha256=work.sig,
        lengths=work.lengths,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        deterministic=True,
        graphs=shapes,
        results=results,
    )
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--active", type=int, default=18)
    parser.add_argument("--tile", type=int, default=160)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--cap", type=int, default=352)
    parser.add_argument("--lead", type=int, default=96)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compare-previous", action="store_true")
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--knee", action="store_true")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--max-ready", action="store_true")
    parser.add_argument("--buffer", action="store_true")
    args = parser.parse_args()
    if args.buffer and not args.max_ready:
        parser.error("--buffer requires --max-ready")
    if args.max_ready and not args.oracle:
        parser.error("--max-ready requires --oracle")
    if args.oracle and not args.knee:
        parser.error("--oracle requires --knee")
    assert os.environ.get("RECLAIM_DETERMINISTIC") == "1"
    assert args.cap > 16 * args.active and args.rounds >= 2 and 0 < args.lead < args.tile
    launch(lambda cache: run(cache, args))
