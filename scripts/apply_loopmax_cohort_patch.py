"""Split LoopMax rounds into cohorts by per-request speculation value.

Every round currently runs one packed graph over all lanes: the extension stage and the
deep verification cover each lane's blocks whether or not the lane was allowed to chain a
second block. Per-request `room` alone therefore changes proposals, not rows (measured:
+0.45% against a global depth cap's +21.6%). This patch runs lanes whose historical
acceptance rate clears `LOOPMAX_COHORT_RATE` as their own depth-`LOOPMAX_COHORT_BLOCKS`
cohort, and the rest as a depth-1 cohort, merging the outputs in the original lane order.

Apply to the pristine `rounds.orig` (the file `cp rounds.orig rounds.py` restores).
"""
from pathlib import Path

path = Path("loopmax/sglang/runtime/rounds.py")
source = path.read_text()

source = source.replace(
    "from collections import Counter\nimport logging",
    "from collections import Counter\nfrom types import SimpleNamespace\nimport logging",
    1,
)

old_def = """    @torch.inference_mode()
    def run(self, batch, prefixes, remaining, stops, reserve, prompt=None):"""
new_def = '''    @torch.inference_mode()
    def run(self, batch, prefixes, remaining, stops, reserve, prompt=None):
        """One round, or two cohorts of lanes with different speculation value."""
        n = len(prefixes)
        rate_floor = float(os.environ.get("LOOPMAX_COHORT_RATE", "0.80"))
        blocks = int(os.environ.get("LOOPMAX_COHORT_BLOCKS", "2"))
        if prompt is not None or n < 2 or blocks < 2 or any(req.finished() for req in batch.reqs):
            return self._run_group(batch, prefixes, remaining, stops, reserve, prompt=prompt)
        rates = []
        for req in batch.reqs:
            stats = getattr(req, "loopmax_stats", None)
            proposed = stats.get("proposed_tokens", 0) if stats else 0
            rates.append(stats["accepted_tokens"] / proposed if proposed else 0.0)
        long = [i for i, rate in enumerate(rates) if rate >= rate_floor]
        if not long:
            return self._run_group(batch, prefixes, remaining, stops, reserve, depth=1)
        if len(long) == n:
            return self._run_group(batch, prefixes, remaining, stops, reserve, depth=blocks)
        short = [i for i in range(n) if rates[i] < rate_floor]
        cohorts = []
        for indices, depth in ((long, blocks), (short, 1)):

            def sub_reserve(local, ends, round_up=True, indices=indices):
                return reserve([indices[i] for i in local], ends, round_up=round_up)

            sub = SimpleNamespace(
                reqs=[batch.reqs[i] for i in indices],
                spec_info=SimpleNamespace(bonus_tokens=batch.spec_info.bonus_tokens[indices]),
                req_pool_indices=batch.req_pool_indices[indices],
                seq_lens=batch.seq_lens[indices],
            )
            out = self._run_group(sub, [prefixes[i] for i in indices],
                                  [remaining[i] for i in indices],
                                  [stops[i] for i in indices], sub_reserve, depth=depth)
            if out is None:
                return None
            cohorts.append((indices, out))
        width = max(out[0].shape[1] for _, out in cohorts)
        device = batch.seq_lens.device
        ids = torch.zeros((n, width), dtype=cohorts[0][1][0].dtype, device=device)
        accepted = torch.empty(n, dtype=cohorts[0][1][1].dtype, device=device)
        anchors = torch.empty(n, dtype=cohorts[0][1][2].dtype, device=device)
        lengths = torch.empty(n, dtype=batch.seq_lens.dtype, device=device)
        proposals = torch.empty(n, dtype=cohorts[0][1][4].dtype, device=device)
        stats = [None] * n
        for indices, (o_ids, o_accepted, o_anchors, o_lengths, o_proposals, o_stats) in cohorts:
            ids[indices, :o_ids.shape[1]] = o_ids
            accepted[indices] = o_accepted
            anchors[indices] = o_anchors
            lengths[indices] = o_lengths
            proposals[indices] = o_proposals
            for local, index in enumerate(indices):
                stats[index] = o_stats[local]
        return ids, accepted, anchors, lengths, proposals, stats

    @torch.inference_mode()
    def _run_group(self, batch, prefixes, remaining, stops, reserve, prompt=None, depth=None):'''
assert source.count(old_def) == 1
source = source.replace(old_def, new_def, 1)

old_depths = """        depths = [max(1, min(self.depth, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]"""
new_depths = """        limit = self.depth if depth is None else depth
        depths = [max(1, min(limit, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]"""
assert source.count(old_depths) == 1
source = source.replace(old_depths, new_depths, 1)
path.with_suffix(".before-cohort").write_text(path.read_text())
path.write_text(source)
print("patched", path)
