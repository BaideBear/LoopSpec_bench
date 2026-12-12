"""Overlap known prompt rows with unconfirmed decode positions on exact loop KV.

The wrapper expands the input at the final prompt position to a contiguous
teacher-forced block. It preserves a per-request causal chain. Only the last
prompt row can generate a new token. Never feed a guess in place of input.
"""
from collections import Counter
from document_joint import Arm, joint_serve


class PromptBatch:
    def __init__(self, engine, start_depth, *, freeze=False, limit=False):
        assert engine.defer and engine.joint and engine.width == 4
        assert start_depth in (8,16,24,32)
        assert not (limit and freeze)
        self.engine = engine
        self.n, self.tail, self.width, self.joint = engine.n, engine.tail, engine.width, engine.joint
        self.seeds, self.lengths = engine.seeds, engine.lengths
        self.prompt = engine.batch.suffixes
        self.cap = self.width*self.n
        self.gate = start_depth//4
        self.freeze, self.limit = freeze, limit
        self.clock = 0
        self.first_read = {}
        self.extra = Counter()

    def reset_stats(self):
        self.engine.reset_stats()
        self.engine.split = False
        self.engine.narrow = False
        self.counts = dict(pre=0,core=0,head=0)
        self.packs = self.engine.packs
        self.calls = self.engine.calls

    def select(self, active, decisions, tick):
        self.clock = tick
        # Before the first output, the earliest cell is a block of known
        # inputs. Suppressing its first proposal does not stall this block.
        out = []
        for r, i, role in decisions:
            if not r.tokens:
                age = tick-r.path[0].birth
                if age < self.gate:
                    assert i == 0 and role == "extend"
                    continue
                if i == 0:
                    self.first_read.setdefault(r.rid, tick)
                if role == "commit":
                    self.extra["starts_with_child"] += int(len(r.path)>1)
            out.append((r,i,role))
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
                        self.extra["final_prompt"] += len(prompt)
                if materialize:
                    expanded.extend((rid,j,x,layer) for j,x in enumerate(prompt[:-1],1))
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
        row.update(threshold=4*self.gate, freeze=self.freeze, limit=self.limit,
                   physical=physical, prefill_traces={k:v for k,v in self.extra.items()
                                                       if isinstance(k,str)})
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
