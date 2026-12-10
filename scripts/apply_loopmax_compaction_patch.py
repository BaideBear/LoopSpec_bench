"""Compaction prototype for the LoopMax 1-block round.

After the front (drafter + shallow 8-loop stage), each lane keeps only
`min(shallow_match + 1, 16)` rows. The kept widths are shaved down to a bucket
(sum of widths rounded down to LOOPMAX_COMPACT_STEP), the survivors are
gathered into a dense batch of exactly `bucket` rows, the 24-loop deep stage
runs on it, and `verify_packed` caps acceptance at each lane's kept width.
Dropped rows are re-drafted next round, so greedy output is unchanged.

Apply to the pristine `rounds.orig` (restore with `cp rounds.orig rounds.py`).
Env: LOOPMAX_COMPACT=1, LOOPMAX_COMPACT_STEP=32, LOOPMAX_COMPACT_GRAPHS=8.
This prototype handles depth=1 without a fused prompt slab; other rounds fall
back to the stock finish graph.
"""
from pathlib import Path

path = Path("loopmax/sglang/runtime/rounds.py")
source = path.read_text()

# 1) The shallow verdict is needed at depth=1 as well: it is the cut point.
old = """            carried, _ = rt.forward_stage(first.batch, None, False)
            if self.depth > 1:
                self._verdict(0, candidates, rt.project_rows(first.batch, ids[:rows16], carried[:rows16]), None)
"""
new = """            carried, _ = rt.forward_stage(first.batch, None, False)
            self._verdict(0, candidates, rt.project_rows(first.batch, ids[:rows16], carried[:rows16]), None)
"""
assert source.count(old) == 1
source = source.replace(old, new, 1)

# 2) State for the compact finishes, after the stock finishes are captured.
old = """        self.finishes = {0: capture(rt, self._finish_first, pool)}
"""
new = """        self.finishes = {0: capture(rt, self._finish_first, pool)}
        self.pool = pool
        self.compact = os.environ.get("LOOPMAX_COMPACT") == "1" and depth == 1 and slab_rows == 0
        self.compact_step = int(os.environ.get("LOOPMAX_COMPACT_STEP", "32"))
        self.compact_limit = int(os.environ.get("LOOPMAX_COMPACT_GRAPHS", "8"))
        self.compacts = {}
        self.gather = torch.zeros(size * BLOCK_WIDTH, dtype=torch.long, device=device)
"""
assert source.count(old) == 1
source = source.replace(old, new, 1)

# 3) Compact finish methods, inserted before the stock first-block finish.
anchor = """    # ---- finish: the full stage over every block, the walk along each lane's chain
"""
methods = '''    # ---- compact finish: the deep stage only on the rows the shallow verdict keeps
    def _compact_entry(self, bucket):
        entry = self.compacts.get(bucket)
        if entry is not None:
            return entry
        if len(self.compacts) >= self.compact_limit or torch.cuda.mem_get_info(self.runtime.device)[0] < (3 << 30):
            return None
        rt, size = self.runtime, self.size
        base, rem = divmod(bucket, size)
        widths = [base + 1] * rem + [base] * (size - rem)
        assert sum(widths) == bucket and max(widths) <= BLOCK_WIDTH
        stage = Stage(rt, widths, max_width=BLOCK_WIDTH)
        carried = torch.zeros((bucket, self.state[1].shape[1]), dtype=self.state[1].dtype, device=rt.device)

        def body():
            with stage.active():
                hidden, _ = rt.forward_stage(stage.batch, carried, False)
                predictions = rt.project_rows(stage.batch, stage.batch.input_ids[:bucket], hidden[:bucket])
                out = verify_packed(stage.batch.input_ids[:bucket], predictions,
                                    stage.batch.extend_start_loc[:size], stage.widths[:size],
                                    None, self.anchors, self.visible, BLOCK_WIDTH)
                return (*out, stage.widths[:size] - 1)

        stage.bind()
        entry = self.compacts[bucket] = (stage, carried, *capture(rt, body, self.pool))
        return entry

    def finish_compact(self, live):
        """Return a compacted finish result for the first `live` lanes, or None to use the stock finish."""
        size, step = self.size, self.compact_step
        if size < 8:
            return None
        keep = (self.match[0] + 1).clamp(max=BLOCK_WIDTH)
        keep[live:] = 1
        rows = int(keep.sum())
        if rows >= BLOCK_WIDTH * size:
            return None
        bucket = max(size, rows // step * step)
        if bucket < size:
            return None
        keep_list = keep.tolist()
        excess = rows - bucket
        while excess > 0:
            lane = max(range(size), key=lambda i: keep_list[i])
            if keep_list[lane] <= 1:
                return None
            keep_list[lane] -= 1
            excess -= 1
        entry = self._compact_entry(bucket)
        if entry is None:
            return None
        stage, carried, graph, out = entry
        index = []
        for lane, width in enumerate(keep_list):
            index.extend(range(lane * BLOCK_WIDTH, lane * BLOCK_WIDTH + width))
        self.gather[:bucket].copy_(torch.tensor(index, dtype=torch.long, device=self.runtime.device))
        ids, front = self.state
        stage.rows[:size].copy_(self.rows)
        stage.prefix[:size].copy_(self.visible)
        stage.widths[:size].copy_(torch.tensor(keep_list, dtype=torch.int32, device=self.runtime.device))
        stage.set_widths()
        stage.batch.input_ids[:bucket].copy_(ids.index_select(0, self.gather[:bucket]))
        carried[:bucket].copy_(front.index_select(0, self.gather[:bucket]))
        stage.bind()
        graph.replay()
        return (out[0][:live], out[1][:live], out[2][:live], out[3][:live], out[4][:live])

'''
assert source.count(anchor) == 1
source = source.replace(anchor, methods + anchor, 1)

# 4) Use the compact finish when enabled; otherwise keep the stock path.
old = """        entry.front.replay()
        levels = 0
        for level in range(1, max(depths)):
            # One small readback per level: the round goes deeper when half of its lanes are at the gate.
            gated = int(entry.gated[level - 1])
            if not gated or 2 * gated < n:
                break
            entry.extends[level].replay()
            levels = level
        graph, out = entry.finishes[levels]
        graph.replay()
        ids, accepted, next_anchors, next_lengths, proposals = (value[:n].clone() for value in out[:5])
"""
new = """        entry.front.replay()
        levels = 0
        compact = entry.finish_compact(n) if (entry.compact and layout is None) else None
        if compact is not None:
            ids, accepted, next_anchors, next_lengths, proposals = (value.clone() for value in compact)
            self.counters["compact_rounds"] += 1
        else:
            for level in range(1, max(depths)):
                # One small readback per level: the round goes deeper when half of its lanes are at the gate.
                gated = int(entry.gated[level - 1])
                if not gated or 2 * gated < n:
                    break
                entry.extends[level].replay()
                levels = level
            graph, out = entry.finishes[levels]
            graph.replay()
            ids, accepted, next_anchors, next_lengths, proposals = (value[:n].clone() for value in out[:5])
"""
assert source.count(old) == 1
source = source.replace(old, new, 1)

path.with_suffix(".before-compact").write_text(path.read_text())
path.write_text(source)
print("patched", path)
