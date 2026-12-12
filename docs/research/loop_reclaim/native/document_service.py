"""Continuous decode service on a prefilled document. No HTTP or prefill timing."""
from dataclasses import dataclass, field
from statistics import mean
from time import perf_counter
import math


@dataclass
class Request:
    rid: int
    length: int  # Private length including the current input.
    token: int
    scheduled_ms: float
    admitted: int = -1
    admitted_ms: float = -1
    depth: int = 0  # In units of four recurrences.
    proposal: int | None = None
    child_depth: int = 0
    tokens: list = field(default_factory=list)
    emitted: list = field(default_factory=list)

    def row(self, layer):
        return (self.rid, self.length, self.token, layer)

    def child(self, layer):
        return (self.rid, self.length + 1, self.proposal, layer)


def summarize(values):
    return dict(mean=round(mean(values), 4), p95=round(sorted(values)[math.ceil(.95 * len(values)) - 1], 4),
                worst=round(max(values), 4))


def decode(eng, mode, positions, spacing_ms=0, interval=4, solo=False, sync=lambda: None):
    assert mode in ("ar", "fixed", "group", "wait")
    assert 1 <= interval < 8 and spacing_ms >= 0
    assert positions > 0 and positions + max(eng.lengths) <= eng.tail
    eng.reset_stats()
    eng.split = solo
    requests = [Request(i, size + 1, seed, i * spacing_ms)
                for i, (size, seed) in enumerate(zip(eng.lengths, eng.seeds, strict=True))]
    tick = attempts = hits = inherited = completed = 0
    sync()
    t0 = perf_counter()
    while completed < len(requests):
        now = (perf_counter() - t0) * 1000
        active = []
        for req in requests:
            if len(req.tokens) == positions:
                continue
            if req.admitted == -1:
                if now < req.scheduled_ms or (mode == "wait" and tick % interval):
                    continue
                req.admitted, req.admitted_ms = tick, now
            active.append(req)
        if not active:
            raise ValueError("empty decode window, reduce spacing or increase output length")
        propose = [r for r in active if r.depth > 0 and r.proposal is None
                   and len(r.tokens) + 1 < positions and (
                       (mode in ("fixed", "wait") and r.depth >= interval)
                       or (mode == "group" and tick % interval == 0))]
        if propose:
            guesses = eng.run("head", [r.row(130) for r in propose])
            for r, guess in zip(propose, guesses, strict=True):
                r.proposal = guess
            attempts += len(propose)
        inputs, rows = [], []
        for r in active:
            if r.depth == 0:
                inputs.append(r.row(0))
            rows.append(r.row(2 + 16 * r.depth))
            if r.proposal is not None:
                # Parent has already written all KV this child needs.
                assert r.child_depth < r.depth
                if r.child_depth == 0:
                    inputs.append(r.child(0))
                rows.append(r.child(2 + 16 * r.child_depth))
        if inputs:
            eng.run("pre", inputs)
        rows.sort(key=lambda row: row[3])
        eng.run("core", rows)
        finish = []
        for r in active:
            r.depth += 1
            r.child_depth += int(r.proposal is not None)
            if r.depth == 8:
                finish.append(r)
        if finish:
            final = eng.run("head", [r.row(130) for r in finish])
            delivered = (perf_counter() - t0) * 1000
            for r, target in zip(finish, final, strict=True):
                # A miss causes a fresh prelude at this position. No old suffix
                # key is consulted before being overwritten at the same layer.
                hit = r.proposal is not None and r.proposal == target
                r.depth = r.child_depth if hit else 0
                inherited += r.depth
                hits += int(hit)
                r.proposal, r.child_depth = None, 0
                r.tokens.append(target)
                r.emitted.append(delivered)
                r.token = target
                r.length += 1
                completed += int(len(r.tokens) == positions)
        else:
            sync()  # Admission uses observed GPU completion, not CPU enqueue time.
        tick += 1
    sync()
    ms = (perf_counter() - t0) * 1000
    assert eng.counts["core"] >= eng.n * positions * 8
    return dict(mode=mode, spacing_ms=spacing_ms, solo=solo, interval=interval,
                ticks=tick, attempts=attempts, hits=hits, inherited=inherited,
                calls=eng.calls, packs=eng.packs, rows=eng.counts, ms=round(ms, 4),
                tps=round(eng.n * positions * 1000 / ms, 3),
                admission=summarize([r.admitted_ms-r.scheduled_ms for r in requests]),
                first=summarize([r.emitted[0]-r.scheduled_ms for r in requests]),
                completion=summarize([r.emitted[-1]-r.scheduled_ms for r in requests]),
                gaps=summarize([b-a for r in requests for a,b in zip(r.emitted, r.emitted[1:])])
                     if positions > 1 else None,
                admitted=[r.admitted for r in requests],
                admitted_ms=[round(r.admitted_ms, 4) for r in requests],
                emitted_ms=[[round(t, 4) for t in r.emitted] for r in requests],
                tokens=[r.tokens for r in requests])
