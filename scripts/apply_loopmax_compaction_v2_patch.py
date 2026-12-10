"""Compaction v2: GPU-side gather index and multi-filler padding.

Same mechanism as v1 (cut the deep stage at the shallow match), but the gather
index is built with GPU ops instead of a Python loop + H2D, and the bucket is
padded with two <=16-row filler sequences instead of shaving kept rows.
"""
from pathlib import Path

path = Path("loopmax/sglang/runtime/rounds.py")
source = path.read_text()

old = """            carried, _ = rt.forward_stage(first.batch, None, False)
            if self.depth > 1:
                self._verdict(0, candidates, rt.project_rows(first.batch, ids[:rows16], carried[:rows16]), None)
"""
new = """            carried, _ = rt.forward_stage(first.batch, None, False)
            self._verdict(0, candidates, rt.project_rows(first.batch, ids[:rows16], carried[:rows16]), None)
"""
assert source.count(old) == 1
source = source.replace(old, new, 1)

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

anchor = """    # ---- finish: the full stage over every block, the walk along each lane's chain
"""
methods = '''    # ---- compact finish: GPU-side gather, two filler sequences pad the bucket
    def _compact_entry(self, bucket):
        entry = self.compacts.get(bucket)
        if entry is not None:
            return entry
        if len(self.compacts) >= self.compact_limit or torch.cuda.mem_get_info(self.runtime.device)[0] < (3 << 30):
            return None
        rt, size = self.runtime, self.size
        count = size + 2
        base, rem = divmod(bucket, count)
        widths = [base + 1] * rem + [base] * (count - rem)
        assert sum(widths) == bucket and 1 <= max(widths) <= BLOCK_WIDTH
        stage = Stage(rt, widths, max_width=BLOCK_WIDTH)
        for i in range(size, count):
            stage.rows[i] = 0
            stage.prefix[i] = 0
        carried = torch.zeros((bucket, self.state[1].shape[1]), dtype=self.state[1].dtype, device=rt.device)
        pad_anchors = torch.zeros(count, dtype=torch.long, device=rt.device)
        pad_visible = torch.zeros(count, dtype=torch.int32, device=rt.device)

        def body():
            with stage.active():
                hidden, _ = rt.forward_stage(stage.batch, carried, False)
                predictions = rt.project_rows(stage.batch, stage.batch.input_ids[:bucket], hidden[:bucket])
                out = verify_packed(stage.batch.input_ids[:bucket], predictions,
                                    stage.batch.extend_start_loc[:count], stage.widths[:count],
                                    None, pad_anchors, pad_visible, BLOCK_WIDTH)
                return (*out, stage.widths[:count] - 1)

        stage.bind()
        entry = self.compacts[bucket] = (stage, carried, pad_anchors, pad_visible, *capture(rt, body, self.pool))
        return entry

    def finish_compact(self, live):
        size, step = self.size, self.compact_step
        if size < 8:
            return None
        keep = (self.match[0] + 1).clamp(max=BLOCK_WIDTH)
        keep[live:] = 1
        rows = int(keep.sum())
        if rows >= BLOCK_WIDTH * size:
            return None
        bucket = max(size + 2, (rows + step - 1) // step * step)
        if bucket == rows:
            bucket += step
        if bucket >= BLOCK_WIDTH * size:
            return None
        pad = bucket - rows
        if pad > 2 * BLOCK_WIDTH:
            return None
        entry = self._compact_entry(bucket)
        if entry is None:
            return None
        stage, carried, pad_anchors, pad_visible, graph, out = entry
        dev = self.runtime.device
        cum = torch.cumsum(keep, 0)
        starts = cum - keep
        index = (torch.arange(rows, device=dev)
                 - torch.repeat_interleave(starts.long(), keep)
                 + torch.repeat_interleave(torch.arange(size, device=dev) * BLOCK_WIDTH, keep))
        self.gather[:rows].copy_(index)
        ids, front = self.state
        f1 = min(pad, BLOCK_WIDTH)
        f2 = pad - f1
        stage.rows[:size].copy_(self.rows)
        stage.prefix[:size].copy_(self.visible)
        stage.widths[:size].copy_(keep)
        stage.widths[size].fill_(f1)
        stage.widths[size + 1].fill_(f2)
        stage.set_widths()
        stage.batch.input_ids[:rows].copy_(ids.index_select(0, self.gather[:rows]))
        stage.batch.input_ids[rows:bucket].zero_()
        carried[:rows].copy_(front.index_select(0, self.gather[:rows]))
        carried[rows:bucket].zero_()
        pad_anchors[:size].copy_(self.anchors)
        pad_anchors[size:].zero_()
        pad_visible[:size].copy_(self.visible)
        pad_visible[size:].zero_()
        stage.bind()
        graph.replay()
        return (out[0][:live], out[1][:live], out[2][:live], out[3][:live], out[4][:live])

'''
assert source.count(anchor) == 1
source = source.replace(anchor, methods + anchor, 1)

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

path.with_suffix(".before-compact-v2").write_text(path.read_text())
path.write_text(source)
print("patched v2", path)
