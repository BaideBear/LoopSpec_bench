"""First response block from a known prompt anchor on unmodified LoopMax weights.

Test whether the drafter can read an unfinished prompt's R8 cache. R32
processes the prompt and verifies candidates in a single causal pass. Controls
use ordinary prefill, or leave the last anchor until a fully cached draft.
"""

import argparse
import json
import os
from pathlib import Path
import random
from statistics import mean
import time
import torch

from harness import ROOT, MODEL, launch, allocate
from matched import fingerprint
from pair import encode


def panel(args):
    from loopmax.evaluation.tasks import _prompt
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    records = json.loads((ROOT / "runtime/data/loopspec_bench/cohort.json").read_text())["records"]
    panels = []
    for name in args.datasets.split(","):
        rows = [r for r in records if r["dataset"] == name]
        for j in range(args.groups):
            offset = args.offset + j * args.batch
            selected = rows[offset : offset + args.batch]
            assert len(selected) == args.batch
            seqs, copies = [], []
            for row in selected:
                if args.template == "cohort":
                    seqs.append(row["input_ids_by_model"]["huginn-3.5b"])
                else:
                    q = row.get("question") or row["prompt"]
                    text = _prompt(name, dict(prompt=q, problem=q, question=q))
                    seqs.append(tok.encode(text, add_special_tokens=False).ids)
                    if name == "humaneval" and "copy" in getattr(args, "modes", "").split(","):
                        # Strong template-specific control, use only the source code in the query.
                        code = text.split("\n```\n", 1)[1].rsplit("\n```\n", 1)[0]
                        guess = tok.encode(code, add_special_tokens=False).ids[:16]
                        copies.append(guess + [0] * (16 - len(guess)))
            panels.append((name, offset, seqs, copies))
    return panels


class FirstBlock:
    def __init__(self, cache, slots, seqs, args):
        self.cache, self.rt = cache, cache.runtime
        self.slots = slots
        self.lengths = list(map(len, seqs))
        self.seqs = seqs
        self.n = len(slots)
        self.limit = args.tokens
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}

    def stage(self, lengths):
        from loopmax.sglang.runtime.packed import Stage

        s = Stage(self.rt, lengths)
        s.rows.copy_(self.rt._tensor(self.slots))
        return s

    def capture(self, mode):
        from loopmax.sglang.runtime.rounds import capture
        from loopmax.sglang.runtime.packed import verify_packed

        rt, n = self.rt, self.n
        if mode == "copy":
            assert n == len(self.copies)
            s = self.stage([p + 16 for p in self.lengths])
            s.batch.input_ids.copy_(
                rt._tensor([t for q, c in zip(self.seqs, self.copies) for t in q + c])
            )
            pick = (
                s.meta.cu_seqlens_q[1:, None].long()
                - 17
                + torch.arange(17, device=rt.device)[None, :]
            ).flatten()
            starts = rt._tensor([17 * i for i in range(n)], torch.int32)
            widths = torch.full_like(starts, 17)
            initial = rt._tensor([k - 1 for k in self.lengths], torch.int32)

            def copy_body():
                s.bind()
                with s.active():
                    h, _ = rt.forward_stage(s.batch, None, False)
                    f, _ = rt.forward_stage(s.batch, h, False)
                    ids = s.batch.input_ids.index_select(0, pick)
                    pred = rt.project_rows(s.batch, ids, f.index_select(0, pick))
                    return verify_packed(ids, pred, starts, widths, None, ids[::17], initial, 17)[
                        :2
                    ]

            graph, out = capture(rt, copy_body, self.pool)
            self.graphs[mode] = (graph, out, copy_body)
            return
        normal = mode == "normal"
        seed = mode == "seed"
        cross = mode in ("cross", "seed")
        assert mode in ("normal", "cross", "defer", "seed")
        span = 16 + int(seed)
        lengths = [k - int(not normal and not seed) for k in self.lengths]
        prompt = self.stage(lengths)
        # Fixed inputs are already on the device in every mode.
        prompt.batch.input_ids.copy_(
            rt._tensor([t for row, k in zip(self.seqs, lengths) for t in row[:k]])
        )
        visible = rt._tensor(lengths, torch.int32)
        committed = torch.zeros_like(visible) if cross else visible
        last = prompt.meta.cu_seqlens_q[1:].long() - 1
        if not normal:
            block = self.stage([16] * n)
            block.prefix.copy_(visible)
            anchors = rt._tensor([s[-1] for s in self.seqs])
            starts = rt._tensor([i * span for i in range(n)], torch.int32)
            widths = torch.full_like(visible, span)
            if cross:
                # Shallow prompt rows precede shallow block rows in memory.
                # Deep attention needs one continuous causal sequence per owner.
                deep = self.stage([k + 16 for k in lengths])
                source = []
                take = []
                p = 0
                for i, k in enumerate(lengths):
                    source.extend(range(p, p + k))
                    take.extend(range(len(source) - int(seed), len(source) + 16))
                    source.extend(range(sum(lengths) + i * 16, sum(lengths) + (i + 1) * 16))
                    p += k
                order = rt._tensor(source)
                pick = rt._tensor(take)

        def body():
            prompt.bind()
            with prompt.active():
                h, _ = rt.forward_stage(prompt.batch, None, False)
                if seed:
                    # R8's first token is tentative. R32 must score even the anchor.
                    guess = rt.project_rows(prompt.batch, prompt.batch.input_ids[last], h[last])
                if not cross:
                    final, _ = rt.forward_stage(prompt.batch, h, False)
                    if normal:
                        pred = rt.project_rows(
                            prompt.batch, prompt.batch.input_ids[last], final[last]
                        )
                        return pred[:, None], torch.ones_like(visible)
            block.bind()
            with block.active():
                start_ids = guess if seed else anchors
                draft = rt.drafter.propose_blocks(start_ids, block.pages, visible, committed)
                ids = block.batch.input_ids.view(n, 16)
                ids[:, 0].copy_(start_ids)
                ids[:, 1:].copy_(draft)
                carried, _ = rt.forward_stage(block.batch, None, False)
                if not cross:
                    _, pred = rt.forward_stage(block.batch, carried, True)
            scored = block.batch.input_ids
            if cross:
                deep.bind()
                with deep.active():
                    deep.batch.input_ids.copy_(
                        torch.cat((prompt.batch.input_ids, block.batch.input_ids)).index_select(
                            0, order
                        )
                    )
                    joined = torch.cat((h, carried)).index_select(0, order)
                    final, _ = rt.forward_stage(deep.batch, joined, False)
                    if seed:
                        scored = deep.batch.input_ids.index_select(0, pick)
                    pred = rt.project_rows(deep.batch, scored, final.index_select(0, pick))
            return verify_packed(
                scored, pred, starts, widths, None, anchors, visible - int(seed), span
            )[:2]

        graph, out = capture(rt, body, self.pool)
        self.graphs[mode] = (graph, out, body)

    def serve(self, mode, warm):
        # The exact same native compacting LoopMax path handles every tail.
        rt = self.rt
        graph, out, _ = self.graphs[mode]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        graph.replay()
        first = encode(out, self.n)
        times = [1000 * (time.perf_counter() - t0)]
        counts = [list(map(len, first))]
        ledger = [x[: self.limit] for x in first]
        while True:
            live = [i for i, x in enumerate(ledger) if len(x) < self.limit]
            if not live:
                break
            size = self.cache._size(len(live))
            if not warm:
                assert (size, 0, 8) in self.cache.graphs
            entry = self.cache._entry(size, 0, 8)
            pad = size - len(live)
            entry.rows.copy_(rt._tensor([self.slots[i] for i in live] + [0] * pad))
            # The last output is the new anchor. It has not been consumed yet.
            entry.visible.copy_(
                rt._tensor(
                    [self.lengths[i] + len(ledger[i]) - 1 for i in live] + [0] * pad, torch.int32
                )
            )
            entry.anchors.copy_(rt._tensor([ledger[i][-1] for i in live] + [0] * pad))
            entry.limit.copy_(
                rt._tensor(
                    [min(16, self.limit - len(ledger[i])) for i in live] + [16] * pad, torch.int32
                )
            )
            entry.front.replay()
            finish, result = entry.finishes[0]
            finish.replay()
            packets = encode(result, len(live))
            times.append(1000 * (time.perf_counter() - t0))
            increments = [0] * self.n
            for i, packet in zip(live, packets):
                assert 1 <= len(packet) <= self.limit - len(ledger[i])
                ledger[i].extend(packet)
                increments[i] = len(packet)
            counts.append(increments)
        return times, counts, ledger

    def check(self, ledger):
        # Fresh full-prompt teacher forcing. No KV from the trial is visible.
        rt = self.rt
        widths = [k + self.limit - 1 for k in self.lengths]
        stage = self.stage(widths)
        ids = [t for q, a in zip(self.seqs, ledger) for t in q + a[:-1]]
        stage.batch.input_ids.copy_(rt._tensor(ids))
        stage.bind()
        pick = rt._tensor(
            [
                sum(widths[: i + 1]) - self.limit + j
                for i in range(self.n)
                for j in range(self.limit)
            ]
        )
        with stage.active():
            state, _ = rt.forward_stage(stage.batch, None, False)
            final, _ = rt.forward_stage(stage.batch, state, False)
            pred = (
                rt.project_rows(stage.batch, stage.batch.input_ids[pick], final[pick])
                .view(self.n, -1)
                .tolist()
            )
        return [
            [i, j] for i, row in enumerate(ledger) for j, t in enumerate(row) if pred[i][j] != t
        ]


def run(cache, args):
    plans = panel(args)
    bounds = [max(len(s[i]) for _, _, s, _ in plans) + args.tokens + 16 for i in range(args.batch)]
    assert sum(bounds) < 15200 and max(bounds) <= 4096
    slots = allocate(cache.runtime, bounds)
    rng = random.Random(7911)
    results = []
    for name, offset, seqs, copies in plans:
        test = FirstBlock(cache, slots, seqs, args)
        test.copies = copies
        modes = args.modes.split(",")
        report = {}
        seen = {}
        for mode in modes:
            test.capture(mode)
            _, counts, ledger = test.serve(mode, True)
            sig = fingerprint(ledger)
            if sig not in seen:
                seen[sig] = test.check(ledger)
            report[mode] = dict(sha=sig, counts=counts, ms=[])
        for _ in range(args.pairs):
            rng.shuffle(modes)
            for mode in modes:
                times, counts, ledger = test.serve(mode, False)
                assert (
                    fingerprint(ledger) == report[mode]["sha"] and report[mode]["counts"] == counts
                )
                report[mode]["ms"].append(times)
        print(
            "BOUNDARY",
            name,
            offset,
            len(seen),
            [len(v) for v in seen.values()],
            [
                (
                    k,
                    v["counts"][0],
                    round(mean(t[0] for t in v["ms"])),
                    round(mean(t[-1] for t in v["ms"])),
                )
                for k, v in report.items()
            ],
            flush=True,
        )
        results.append(
            dict(
                dataset=name,
                offset=offset,
                inputs_sha=fingerprint(seqs),
                lengths=test.lengths,
                target_disagreements=seen,
                results=report,
            )
        )
        del test
    payload = dict(
        config=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        deterministic=True,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        panels=results,
    )
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--groups", type=int, default=2)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--datasets", default="gsm8k,humaneval,math500")
    p.add_argument("--template", choices=("cohort", "loopmax"), default="loopmax")
    p.add_argument("--modes", default="normal,defer,cross")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    assert os.environ.get("RECLAIM_DETERMINISTIC") == "1" and args.tokens >= 2
    launch(lambda cache: run(cache, args))
