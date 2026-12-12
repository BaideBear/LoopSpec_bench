"""Single-pass coda arbitration at fixed launch boundaries.

Final answers, checks of earlier proposals and new leaf predictions may share
one head pass. A row is always masked at its own position, never across requests.
"""
from dataclasses import dataclass
from time import perf_counter
from document_chain import Lane, Cell, measures, summarize


@dataclass(frozen=True)
class Arm:
    name: str
    gap: int = 2
    checks: tuple = ()
    wait: bool = True
    joint: bool = True
    narrow: bool = False


def decisions(lanes, arm, tick, steps, width):
    # Record roles before any outputs arrive. The commit, repair and extension
    # decisions below consume the resulting predictions from left to right.
    if arm.wait and tick % arm.gap:
        return []
    rows = []
    for r in lanes:
        path = r.path
        ending = path[0].birth + 8 == tick
        for i, c in enumerate(path):
            age = tick - c.birth
            if age == 8:
                assert i == 0 or (i == 1 and not r.tokens and c.birth == path[0].birth)
                rows.append((r, i, "commit"))
            elif i+1 < len(path):
                if age in arm.checks:
                    rows.append((r, i, "review"))
            elif (len(path) - int(ending) < width and age >= arm.gap
                  and len(r.tokens) + len(path) < steps):
                rows.append((r, i, "extend"))
    return rows


def joint_serve(engine, arm, steps, spacing_ms, sync=lambda:None, arrivals=None, prefill=None):
    assert 1 < steps <= engine.tail - max(engine.lengths)
    assert engine.joint and engine.width == 4
    assert 2 <= arm.gap <= 4 and all(arm.gap < d < 8 and d % arm.gap == 0 for d in arm.checks)
    assert 8 % arm.gap == 0  # This experiment is restricted to R8 and R16 clocks.
    engine.reset_stats()
    engine.split = False
    engine.narrow = arm.narrow
    assert not arm.narrow or not arm.joint
    if arrivals is None:
        arrivals = [i * spacing_ms for i in range(engine.n)]
    assert len(arrivals) == engine.n and list(arrivals) == sorted(arrivals) and arrivals[0] == 0
    lanes = [Lane(i,l+1,seed,arrivals[i]) for i,(l,seed)
             in enumerate(zip(engine.lengths, engine.seeds, strict=True))]
    tick = completed = proposed = hits = wasted = rejected = 0
    checked = corrected = miss_events = ignored = not_started = 0
    priors = getattr(prefill,"priors",None)
    submitted_priors = discarded_finals = 0
    roles = dict(commit=0, review=0, extend=0)
    group_sizes = []
    sync()
    start = perf_counter()
    while completed < len(lanes):
        now = (perf_counter()-start)*1000
        active = []
        for r in lanes:
            if len(r.tokens) == steps:
                continue
            if r.admitted < 0:
                if now < r.arrival or (arm.wait and tick % arm.gap):
                    continue
                r.admitted, r.admitted_ms = tick, now
                r.path = [Cell(r.seed, r.first_length, tick)]
                if priors is not None:
                    # The known last input and first guess follow one another
                    # causally but start together, like two prompt positions.
                    r.path.append(Cell(priors[r.rid],r.first_length+1,tick))
                    proposed += 1
                    submitted_priors += 1
            active.append(r)
        if not active:
            raise ValueError("empty decode window")
        if prefill is not None:
            for age in prefill.reclaim(active, tick):
                rejected += 1
                wasted += age
                not_started += int(age == 0)
        rows, inputs = [], []
        for r in active:
            prev = -1
            for i,c in enumerate(r.path):
                tied = priors is not None and not r.tokens and i==1 and c.birth==r.admitted
                assert (prev < c.birth or (tied and prev==c.birth))
                assert c.birth <= tick < c.birth + 8
                assert c.length == r.first_length + len(r.tokens) + i
                if arm.wait:
                    assert c.birth % arm.gap == 0
                if tick == c.birth:
                    inputs.append(c.row(r.rid,0))
                rows.append(c.row(r.rid,2+16*(tick-c.birth)))
                prev = c.birth
        if inputs:
            engine.run("pre", inputs)
        rows.sort(key=lambda x:x[3])
        group_sizes.append(len(set(row[3] for row in rows)))
        engine.run("core",rows)
        tick += 1
        decisions_due = decisions(active,arm,tick,steps,engine.width)
        if prefill is not None:
            decisions_due = prefill.select(active, decisions_due, tick)
        if not decisions_due:
            sync()
            continue
        # The CUDA graph's two coda layers scatter all current K/V before
        # any attention reads. Splitting by position serves as the serial
        # control, with the final readout performed before deeper positions.
        results = {}
        batches = [decisions_due] if arm.joint else [
            [item for item in decisions_due if item[1] == i] for i in range(engine.width)]
        for batch in batches:
            if not batch:
                continue
            outputs = engine.run("head",[r.path[i].row(r.rid,130) for r,i,_ in batch])
            for (r,i,role), pred in zip(batch,outputs,strict=True):
                roles[role] += 1
                results.setdefault(r.rid,[]).append((i,role,pred))
        delivered = (perf_counter()-start)*1000
        for r in active:
            items = results.get(r.rid,[])
            shift = 0
            for order,(i,role,pred) in enumerate(items):
                if role == "commit":
                    root = r.path.pop(0)
                    assert root.birth+8 == tick
                    assert i==shift
                    shift += 1
                    r.tokens.append(pred)
                    r.times.append(delivered)
                    if len(r.tokens) == steps:
                        assert not r.path
                        completed += 1
                        break
                    if r.path and r.path[0].token == pred:
                        hits += 1
                        continue
                    # If the first guess was wrong, its simultaneous R32
                    # output cannot be delivered even though it was computed.
                    discarded_finals += sum(x[1]=="commit" for x in items[order+1:])
                    miss_events += int(bool(r.path))
                    wasted += sum(tick - c.birth for c in r.path)
                    rejected += len(r.path)
                    r.path = [Cell(pred,root.length+1,tick)]
                    ignored += len(items)-order-1
                    break
                j = i - shift
                if role == "review":
                    checked += 1
                    if r.path[j+1].token == pred:
                        continue
                    if priors is not None and j==0 and not r.tokens:
                        if not prefill.revise(r,tick,pred):
                            continue
                    corrected += 1
                    wasted += sum(tick - c.birth for c in r.path[j+1:])
                    rejected += len(r.path)-j-1
                    del r.path[j+1:]
                assert j == len(r.path)-1
                r.path.append(Cell(pred,r.path[j].length+1,tick))
                proposed += 1
                ignored += len(items)-order-1
                break
    sync()
    elapsed = (perf_counter()-start)*1000
    n = engine.n * steps
    assert hits + rejected == proposed
    assert engine.counts["core"] == 8*n + wasted
    assert engine.counts["pre"] == n + rejected - not_started
    assert roles["commit"] == n + discarded_finals and engine.counts["head"] == sum(roles.values())
    assert sum(roles.values()) == n + proposed - submitted_priors + checked - corrected + ignored
    return dict(name=arm.name, spacing=spacing_ms, ms=round(elapsed,4), ticks=tick,
                head_roles=roles, submitted_priors=submitted_priors, discarded_finals=discarded_finals,
                checks_applied=checked, corrected=corrected,
                ignored=ignored, not_started=not_started, root_misses=miss_events, rejected=rejected, waste=wasted,
                proposed=proposed, hits=hits, groups=group_sizes, packs=engine.packs,
                calls=engine.calls, rows=engine.counts,
                arrivals_ms=list(arrivals), admitted_ms=[round(r.admitted_ms,4) for r in lanes],
                tokens=[r.tokens for r in lanes], admitted=[r.admitted for r in lanes],
                emitted_ms=[[round(v,4) for v in r.times] for r in lanes],
                first=measures(lanes,lambda r:r.times[0]),
                completion=measures(lanes,lambda r:r.times[-1]),
                gaps=summarize([b-a for r in lanes for a,b in zip(r.times,r.times[1:])]))
