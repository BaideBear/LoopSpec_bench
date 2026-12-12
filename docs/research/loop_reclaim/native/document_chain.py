"""True speculative chains with synchronous or free-running launch times.

One tick = four loops. One candidate per pending position. No depth aliasing.
An intermediate coda may help *propose* a descendant. Every final readout
sees only full-depth coda entries to its left, including after rejection.
"""
from dataclasses import dataclass, field
from time import perf_counter
from document_service import summarize


@dataclass
class Cell:
    token: int
    length: int
    birth: int

    def row(self, rid, layer):
        return rid, self.length, self.token, layer


@dataclass
class Lane:
    rid: int
    first_length: int
    seed: int
    arrival: float
    admitted: int = -1
    admitted_ms: float = -1
    path: list = field(default_factory=list)
    tokens: list = field(default_factory=list)
    times: list = field(default_factory=list)


@dataclass(frozen=True)
class Schedule:
    name: str
    gap: int
    admission: str
    phases: tuple = ()
    relock: bool = False

    def admit(self, tick):
        if self.admission == "now":
            return True
        if self.admission == "wait":
            return tick % self.gap == 0
        if self.admission == "clock":
            return tick % 8 in self.phases
        raise ValueError(self.admission)

    def propose(self, birth, tick):
        if self.phases:
            return tick > birth and tick % 8 in self.phases
        return tick >= birth + self.gap


def measures(lanes, after):
    return summarize([after(r) - r.arrival for r in lanes])


def serve(engine, policy, steps, spacing_ms, width=4, sync=lambda:None, solo=False):
    assert 1 < steps <= engine.tail - max(engine.lengths)
    assert 1 <= width <= engine.width and spacing_ms >= 0
    if policy.relock:
        assert policy.admission == "wait" and policy.gap > 0
    if policy.phases:
        assert policy.admission == "clock" and 0 in policy.phases
        assert len(set(policy.phases)) == len(policy.phases) <= width
    engine.reset_stats()
    engine.split = solo
    lanes = [Lane(i, l+1, tok, i * spacing_ms) for i,(l,tok)
             in enumerate(zip(engine.lengths, engine.seeds, strict=True))]
    tick = complete = proposed = hits = rejected = wasted = saved = 0
    exact_starts = 0
    starts = [0] * 8
    group_sizes, failed_at = [], []
    sync()
    start = perf_counter()
    while complete < len(lanes):
        now = (perf_counter() - start) * 1000
        active = []
        for r in lanes:
            if len(r.tokens) == steps:
                continue
            if r.admitted < 0:
                if now < r.arrival or not policy.admit(tick):
                    continue
                r.admitted, r.admitted_ms = tick, now
                r.path.append(Cell(r.seed, r.first_length, tick))
                exact_starts += 1
            if r.path[0].birth <= tick:
                active.append(r)
        if not active:
            if not any(r.path and r.path[0].birth > tick for r in lanes):
                raise ValueError("empty decode window")
            # Every remaining lane is paused. Skip a clock boundary without
            # issuing empty GPU work or charging a fictitious kernel.
            group_sizes.append(0)
            tick += 1
            continue
        launch = [r for r in active if len(r.path) < width and len(r.tokens)+len(r.path) < steps
                  and policy.propose(r.path[-1].birth, tick)]
        if launch:
            predicted = engine.run("head", [r.path[-1].row(r.rid, 130) for r in launch])
            for r, token in zip(launch, predicted, strict=True):
                r.path.append(Cell(token, r.path[-1].length+1, tick))
                proposed += 1
        rows, init = [], []
        for r in active:
            prev = -1
            for i, c in enumerate(r.path):
                assert prev < c.birth <= tick < c.birth + 8
                assert c.length == r.first_length + len(r.tokens) + i
                if policy.relock:
                    assert c.birth % policy.gap == 0
                if policy.phases:
                    assert c.birth % 8 in policy.phases
                if c.birth == tick:
                    init.append(c.row(r.rid, 0))
                    starts[tick % 8] += 1
                rows.append(c.row(r.rid, 2 + 16 * (tick - c.birth)))
                prev = c.birth
        if init:
            engine.run("pre", init)
        rows.sort(key=lambda row: row[3])
        group_sizes.append(len(set(row[3] for row in rows)))
        engine.run("core", rows)
        tick += 1
        finishing = [r for r in active if r.path[0].birth + 8 == tick]
        if not finishing:
            sync()
            continue
        targets = engine.run("head", [r.path[0].row(r.rid, 130) for r in finishing])
        delivered = (perf_counter() - start) * 1000
        for r, target in zip(finishing, targets, strict=True):
            root = r.path.pop(0)
            r.tokens.append(target)
            r.times.append(delivered)
            if len(r.tokens) == steps:
                assert not r.path
                complete += 1
                continue
            if r.path and r.path[0].token == target:
                # Promote immutable core state, including the correct depth.
                hits += 1
                saved += tick - r.path[0].birth
                continue
            if r.path:
                failed_at.append(tick)
                rejected += len(r.path)
                wasted += sum(tick-c.birth for c in r.path)
            resume = tick + ((-tick) % policy.gap if policy.relock else 0)
            r.path = [Cell(target, root.length+1, resume)]
            exact_starts += 1
    sync()
    elapsed = (perf_counter() - start) * 1000
    assert exact_starts + hits == steps * len(lanes)
    assert hits + rejected == proposed
    assert engine.counts["core"] == steps * 8 * len(lanes) + wasted
    assert engine.counts["pre"] == exact_starts + proposed
    assert engine.counts["head"] == steps * len(lanes) + proposed
    return dict(name=policy.name, gap=policy.gap, phases=policy.phases, width=width,
                spacing=spacing_ms, solo=solo, ticks=tick, starts=starts,
                groups=group_sizes, calls=engine.calls, packs=engine.packs, rows=engine.counts,
                proposed=proposed, hits=hits, rejected=rejected, failed_at=failed_at,
                wasted=wasted, saved=saved, ms=round(elapsed,4),
                first=measures(lanes, lambda r:r.times[0]),
                completion=measures(lanes, lambda r:r.times[-1]),
                gaps=summarize([b-a for r in lanes for a,b in zip(r.times, r.times[1:])]),
                admitted=[r.admitted for r in lanes],
                admitted_ms=[round(r.admitted_ms,4) for r in lanes],
                emitted_ms=[[round(t,4) for t in r.times] for r in lanes],
                tokens=[r.tokens for r in lanes])
