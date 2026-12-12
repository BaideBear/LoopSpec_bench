"""Overlap known prompt rows with unconfirmed decode positions on exact loop KV.

The wrapper expands the input at the final prompt position to a contiguous
teacher-forced block. It preserves a per-request causal chain. Only the last
prompt row can generate a new token. Never feed a guess in place of input.
"""
from collections import Counter
from document_joint import Arm, joint_serve


class PromptBatch:
    def __init__(self, engine, start_depth, *, freeze=False, limit=False, protect=False, piggyback=False, window=0, priors=None,
                 hold_first=False, stop_at_first=False):
        assert engine.defer and engine.joint and engine.width == 4
        assert start_depth in (8,16,24,32)
        assert not (limit and freeze)
        self.protect, self.piggyback = protect, piggyback
        assert not freeze or not window
        assert 0 <= window <= engine.tail
        self.window = window
        self.priors = priors
        self.hold_first, self.stop_at_first = hold_first, stop_at_first
        assert not (hold_first or stop_at_first) or (priors is not None and start_depth==16)
        self.disagreements = []
        if priors is not None:
            assert len(priors)==engine.n and not (limit or freeze or window or piggyback)
            assert start_depth in (16,32)
        self.open_input = set()
        self.engine = engine
        self.n, self.tail, self.width, self.joint = engine.n, engine.tail, engine.width, engine.joint
        self.seeds, self.lengths = engine.seeds, engine.lengths
        self.prompt = engine.batch.suffixes
        self.cap = self.width*self.n
        self.gate = start_depth//4
        self.freeze, self.limit = freeze, limit
        self.clock = 0
        self.extra = Counter()

    def reset_stats(self):
        self.engine.reset_stats()
        self.engine.head_skip = {}
        self.engine.split = False
        self.engine.narrow = False
        self.counts = dict(pre=0,core=0,head=0)
        self.packs = self.engine.packs
        self.calls = self.engine.calls

    def reclaim(self, active, tick):
        """Re-evaluate at actual arrivals, before writing any row. No lookahead."""
        if not any(not r.tokens for r in active):
            return []
        # Only one row per ongoing root is required. Pending prefill adds
        # all of the known input rows, which can never be reclaimed.
        essential = sum(1 if r.tokens else r.first_length for r in active)
        capacity = ((essential+self.cap-1)//self.cap)*self.cap
        work = essential + sum(len(r.path)-1 for r in active)
        self.extra["pressure_ticks"] += int(work>capacity)
        self.extra["excess_launches"] += (max(work-capacity,0)+self.cap-1)//self.cap
        if not self.protect:
            return []
        lost = []
        while work > capacity:
            # Pop leaves only. Prefer the youngest, then the one not
            # needed by an already streaming request. No target is moved.
            candidates = [r for r in active if len(r.path)>1]
            r = min(candidates,key=lambda r:(tick-r.path[-1].birth, bool(r.tokens), r.rid))
            lost.append(tick - r.path.pop().birth)
            work -= 1
        self.extra["reclaimed"] += len(lost)
        self.extra["reclaimed_age"] += sum(lost)
        return lost

    def revise(self, r, tick, pred):
        # This callback never sees the reference or future arrivals.
        assert self.priors is not None and not r.tokens and len(r.path)>1
        child=r.path[1]
        self.disagreements.append(dict(rid=r.rid,depth=4*(tick-r.admitted),
            old=child.token,new=pred,original=child.birth==r.admitted,applied=not self.hold_first))
        return not self.hold_first

    def select(self, active, decisions, tick):
        self.clock = tick
        self.open_input = {r.rid for r in active if not r.tokens and tick-r.path[0].birth < 8}
        # Before the first output, the earliest cell is a block of known
        # inputs. Suppressing its first proposal does not stall this block.
        out = []
        for r, i, role in decisions:
            if not r.tokens:
                age = tick-r.path[0].birth
                if age < self.gate:
                    assert (i == 0 and role == "extend") or self.priors is not None
                    continue
                if age < 8 and role=="extend":
                    # Respect a recalled first guess in the extension-only arm.
                    if (self.hold_first and i==0) or (self.stop_at_first and i>0):
                        continue
                if role == "commit" and i == 0:
                    self.extra["starts_with_child"] += int(len(r.path)>1)
            out.append((r,i,role))
        if self.piggyback:
            # Only start speculation for the prompt if its provisional
            # readout fits in an existing head call. Account for all rows
            # of the prompt, not just the final logit.
            used = 0
            optional = []
            for r,i,role in out:
                size = r.first_length if not r.tokens and i==0 else 1
                if self.window and r.rid in self.open_input:
                    size = min(size,self.window)
                if not r.tokens and i==0 and role=="extend":
                    optional.append((r.rid,size))
                else:
                    used += size
            free = (-used)%self.cap
            rejected = set()
            for rid,size in optional:
                if size <= free:
                    free -= size
                else:
                    rejected.add(rid)
            self.extra["head_denied"] += len(rejected)
            out = [x for x in out if x[0].rid not in rejected]
        if not self.limit:
            return out
        # Extensions compete only for rows left over in already-needed
        # graph launches. Future arrivals are deliberately unknown here.
        current = sum(len(r.path) + (0 if r.tokens else r.first_length-1) for r in active)
        slack = (-current) % self.cap
        kept = []
        for item in out:
            r,i,role = item
            if role == "extend" and not r.tokens and r.path[0].birth+8 > tick:
                if slack == 0:
                    self.extra["skipped"] += 1
                    continue
                slack -= 1
            kept.append(item)
        return kept

    def run(self, stage, rows):
        self.counts[stage] += len(rows)
        expanded, last = [], []
        skip = {}
        if stage == "head" and self.window:
            # This never applies to a commit. While the known prompt is
            # unfinished no output in its speculative chain is committable.
            skip = {rid:max(0,len(self.prompt[rid])-self.window) for rid in self.open_input}
        self.engine.head_skip = skip
        for rid,length,token,layer in rows:
            prompt = self.prompt[rid]
            if length == len(prompt):
                assert token == prompt[-1]
                materialize = True
                if stage == "head":
                    visit = ("head_visit",rid)
                    self.extra[visit] += 1
                    # Only speculative readouts may reuse an earlier coda.
                    # R32 must overwrite the complete prompt unconditionally.
                    age = self.clock - self.admitted_at[rid]
                    materialize = not self.freeze or self.extra[visit] == 1 or age == 8
                    if age == 8:
                        assert rid not in skip
                        self.extra["final_prompt"] += len(prompt)
                    else:
                        self.extra["provisional_rows_omitted"] += skip.get(rid,0)
                if materialize:
                    lo = skip.get(rid,0)
                    expanded.extend((rid,j,x,layer) for j,x in enumerate(prompt[lo:-1],lo+1))
            expanded.append((rid,length,token,layer))
            last.append(len(expanded)-1)
        if stage == "pre":
            for rid,length,_,_ in rows:
                if length == len(self.prompt[rid]):
                    self.admitted_at[rid] = self.core_ticks
        elif stage == "core":
            self.core_ticks += 1
        # Preserve ascending token order even across a graph boundary.
        # An earlier input has completed every layer a later input needs.
        cap = self.n if stage == "pre" else self.cap
        logits = []
        for lo in range(0,len(expanded),cap):
            y = self.engine.run(stage, expanded[lo:lo+cap])
            if stage == "head":
                logits.extend(y)
        self.engine.head_skip = {}
        if stage == "head":
            return [logits[i] for i in last]

    def bench(self, arrivals, steps, sync):
        self.admitted_at = {}
        self.core_ticks = 0
        policy = Arm("prefill",checks=(4,6))
        row = joint_serve(self,policy,steps,0.,sync=sync,arrivals=arrivals,prefill=self)
        overhead = sum(len(p)-1 for p in self.prompt)
        physical = self.engine.counts
        assert self.extra["final_prompt"] == sum(map(len,self.prompt))
        assert physical["core"] == row["rows"]["core"] + 8*overhead
        assert physical["pre"] == row["rows"]["pre"] + overhead
        assert all(row["admitted"][i]==self.admitted_at[i] for i in range(self.n))
        row.update(window=self.window, protect=self.protect, piggyback=self.piggyback, threshold=4*self.gate, freeze=self.freeze, limit=self.limit,
                   physical=physical, prefill_traces={k:v for k,v in self.extra.items()
                                                       if isinstance(k,str)})
        if self.priors is not None:
            row.update(disagreements=self.disagreements,hold_first=self.hold_first,
                       stop_at_first=self.stop_at_first)
        return row


def serial_reference(engine, steps):
    """Teacher-force each input one token at a time, then do full-depth AR."""
    assert engine.defer
    engine.split = True
    engine.narrow = False
    engine.reset_stats()
    prompts = engine.batch.suffixes
    result = [[] for _ in prompts]
    for pos in range(max(map(len,prompts))+steps-1):
        live = [i for i,p in enumerate(prompts) if len(result[i]) < steps]
        def rows(layer):
            return [(i,pos+1,prompts[i][pos] if pos<len(prompts[i]) else result[i][-1],layer)
                    for i in live]
        engine.run("pre",rows(0))
        for layer in range(2,130,16):
            engine.run("core",rows(layer))
        preds = engine.run("head",rows(130))
        for i,pred in zip(live,preds,strict=True):
            if pos+1 >= len(prompts[i]):
                result[i].append(pred)
    assert all(len(tokens)==steps for tokens in result)
    return result
