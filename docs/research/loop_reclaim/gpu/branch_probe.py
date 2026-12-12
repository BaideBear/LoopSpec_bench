"""Collect local counterfactuals for every lane on a common prefix trajectory.

At each round run both one and two blocks from exactly the same state. The
second execution uses native chain attention and may reorder provisional KV.
Restore the slot map, advance only the single-block trajectory, and compare
all overlapping tokens of the longer result to the completed trajectory.
This experiment estimates gains in token counts and does not measure latency.
"""

import argparse
import json
import os
from pathlib import Path

import torch

from chain_budget import Chains
from harness import launch
from matched import fingerprint
from pair import encode


def run(cache, args):
    w = Chains(cache, args)
    rt = w.rt
    n = w.n
    entry = w.double._entry(n, 0, 8)
    rows = rt._tensor(w.rows)
    entry.rows.copy_(rows)
    entry.anchors.copy_(w.anchor)
    entry.visible.copy_(w.initial)
    entry.limit.fill_(16)
    entry.room.fill_(2)
    ledger = [[] for _ in range(n)]
    extended = [[] for _ in range(n)]
    records = []
    lane = torch.arange(n, device=rt.device)
    mapping = rt.table.index_select(0, rows).clone()
    for tick in range(args.steps):
        entry.front.replay()
        # This is diagnostic readout only. No extra confidence information is free.
        ids, h = entry.state
        m = entry.match[0].long()
        stop = lane * 16 + m
        with entry.first.active():
            logit = rt.logits(entry.first.batch, ids[stop], h[stop]).float()
        top = logit.argmax(-1)
        assert torch.equal(top, entry.anchor[0])
        conf = logit.softmax(-1).amax(-1)
        scores = logit.topk(2, dim=1).values
        gap = scores[:, 0] - scores[:, 1]
        graph, one = entry.finishes[0]
        graph.replay()
        short = encode(one, n)
        old_anchor = one[2].clone()
        old_visible = one[3].clone()
        entry.extends[1].replay()
        graph, two = entry.finishes[1]
        graph.replay()
        long = encode(two, n)
        rt.table.index_copy_(0, rows, mapping)
        entry.visible.copy_(old_visible)
        entry.anchors.copy_(old_anchor)
        group = []
        for i, (a, b, match, m2, prob, margin) in enumerate(
            zip(
                short,
                long,
                m.tolist(),
                entry.match[1].tolist(),
                conf.tolist(),
                gap.tolist(),
                strict=True,
            )
        ):
            assert 1 <= len(a) <= 16 and len(a) <= len(b) <= 32 and b[: len(a)] == a
            cut = match + 1
            if len(b) > len(a):
                assert len(a) == cut and len(b) - cut <= 16
            # With the old unmatched suffix overwritten, a missed anchor can
            # still issue the full-depth correction, but cannot keep the suffix.
            single_path = len(b) if len(b) > len(a) else min(len(a), cut)
            extended[i].append((len(ledger[i]), b))
            ledger[i].extend(a)
            group.append([match, m2, round(prob, 6), round(margin, 5), len(a), len(b), single_path])
        records.append(group)
    # Re-score all outputs independently. Input prompt KV is fixed.
    from long_prefill import LongWork

    errors = LongWork.validate(w, ledger)
    checks = 0
    for row, alternatives in zip(ledger, extended, strict=True):
        for pos, seq in alternatives:
            overlap = min(len(row) - pos, len(seq))
            assert seq[:overlap] == row[pos : pos + overlap]
            checks += overlap
    total = sum(map(len, ledger))
    print("PROBE", total, checks, checks - total, "errors", len(errors), flush=True)
    result = dict(
        config=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        deterministic=True,
        inputs=w.sig,
        lengths=w.lengths,
        output_sha=fingerprint(ledger),
        target_disagreements=errors,
        verified=total,
        matched_positions=checks,
        columns=["match", "second_match", "p8", "gap8", "one", "two", "overwritten"],
        records=records,
    )
    Path(args.output).write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--offset", type=int, default=80)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--datasets", default="humaneval,gsm8k")
    p.add_argument("--template", default="loopmax")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    args.groups = 1
    args.methods = "one"
    args.tokens = args.steps * 16
    assert os.environ.get("RECLAIM_DETERMINISTIC") == "1"
    launch(lambda cache: run(cache, args))
