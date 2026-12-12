"""Off-clock collection of single-block transitions for every greedy prefix.

The table contains no source text or generated token IDs. Score only prefixes
already checked by full-target teacher forcing. Check invariance to two
redirections of all future KV pages.
"""

import torch
from boundary import FirstBlock
from decode_budget import score_draft
from matched import fingerprint


def capture(work, ledger):
    rt = work.rt
    work.rt.table.index_copy_(0, work.row_ids, work.mapping)
    n, limit = work.n, work.limit
    assert n == 32
    checked = 0
    transitions = []
    for start in range(0, len(ledger), 4):
        prompts = work.queue[start : start + 4]
        rows = work.rows[: len(prompts)]
        seqs = ledger[start : start + 4]
        # This full causal pass populates exactly the committed KV read by
        # the drafter, through (but excluding) the final output token.
        reviewer = FirstBlock(work.single, rows, prompts, work.args)
        assert reviewer.check(seqs) == []
        states = [(i, j) for i in range(len(rows)) for j in range(1, limit)]
        batch = [[] for _ in seqs]
        for p in range(0, len(states), n):
            use = states[p : p + n]
            padded = use + [use[-1]] * (n - len(use))
            slots = rt.table.index_select(0, rt._tensor([rows[i] for i, j in padded]))
            anchors = rt._tensor([seqs[i][j - 1] for i, j in padded])
            visible = rt._tensor([len(prompts[i]) + j - 1 for i, j in padded], torch.int32)
            # Feed only an anchor and the public prefix into the 16-position
            # drafter. All target IDs used for scoring stay on the host.
            col = torch.arange(slots.shape[1], device=rt.device)[None, :]
            past = col < visible[:, None]
            safe = torch.where(past, slots, 0)
            other = torch.where(past, slots, slots[:, :1])
            ids, risk = score_draft(rt.drafter, safe, anchors, visible)
            ids2, risk2 = score_draft(rt.drafter, other, anchors, visible)
            assert torch.equal(ids, ids2) and torch.equal(risk, risk2)
            checked += len(use)
            for (i, j), draft, costs in zip(use, ids.tolist(), risk.tolist()):
                available = min(16, limit - j)
                commit = 1
                while commit < available and draft[commit - 1] == seqs[i][j + commit - 1]:
                    commit += 1
                batch[i].append([commit, costs])
        transitions.extend(batch)
    assert checked == len(ledger) * (limit - 1)
    print("PREFIXES", checked, "teacher forcing and mask checks passed", flush=True)
    return dict(
        version=1,
        output_sha=fingerprint(ledger),
        input_sha=fingerprint(work.queue),
        future_pages_checked=checked,
        transitions=transitions,
    )
