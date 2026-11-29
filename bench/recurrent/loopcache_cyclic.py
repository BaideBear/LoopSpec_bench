"""LoopCache M2/M3 phase scheduling and semantic attention routing."""
from dataclasses import dataclass
from math import isfinite

from .runtime import NodeKey, Request, Retention


@dataclass(slots=True)
class _Cell:
    key: NodeKey
    parent: NodeKey | None
    position: int
    token: int
    spec_depth: int = 0
    trusted: bool = False
    merged: bool = False
    fresh: bool = True


@dataclass(frozen=True, slots=True)
class CyclicRow:
    key: NodeKey
    parent: NodeKey | None
    position: int
    token: int
    branch: str
    loop: int
    fresh: bool
    readout: str | None
    compare_token: int | None

    @property
    def id(self):
        return self.key, self.branch

    @property
    def trusted(self):
        return self.branch == "trusted"


@dataclass(frozen=True, slots=True)
class CyclicPass:
    phase: int
    depth: int
    base: int  # Absolute position of the first uncommitted input state.
    rows: tuple[CyclicRow, ...]
    lineage: tuple[NodeKey, ...]


@dataclass(frozen=True, slots=True)
class CyclicReadout:
    token: int
    advantage: float = 0.0
    confidence: float = 0.0


@dataclass(frozen=True, slots=True)
class TailKV:
    position: int
    row_id: tuple[NodeKey, str]
    private_loop: int | None = None  # None means the current pass's K/V.


@dataclass(frozen=True, slots=True)
class AttentionView:
    prefix_loop: int | None  # None denotes the single coda cache.
    prefix_length: int
    tail: tuple[TailKV, ...]
    write_prefix: bool
    write_private: bool = False


@dataclass(frozen=True, slots=True)
class PrefixKV:
    position: int


@dataclass(frozen=True, slots=True)
class CyclicAttentionGroup:
    prefix_loop: int | None
    prefix_length: int
    rows: tuple[CyclicRow, ...]
    tail: tuple[PrefixKV | TailKV, ...]
    tail_mask: tuple[tuple[bool, ...], ...]


def pack_cyclic_views(plan, views):
    """Represent a request's long prefix once per KV loop, with a short masked tail."""
    grouped = {}
    for row in plan.rows:
        if row.id in views:
            grouped.setdefault(views[row.id].prefix_loop, []).append(row)
    if sum(map(len, grouped.values())) != len(views):
        raise ValueError("Attention views must belong to the active phase")
    packs = []
    for loop, rows in grouped.items():
        prefix = min(views[row.id].prefix_length for row in rows)
        reads = [tuple(PrefixKV(pos) for pos in range(prefix, views[row.id].prefix_length))
                 + views[row.id].tail for row in rows]
        tail = tuple(sorted(dict.fromkeys(kv for slots in reads for kv in slots),
                            key=lambda kv: kv.position))
        masks = tuple(tuple(kv in live for kv in tail) for live in map(set, reads))
        packs.append(CyclicAttentionGroup(loop, prefix, tuple(rows), tail, masks))
    return tuple(packs)


def core_views(plan, *, gate=None, cached_draft=()):
    """Read/write paths for one physical core layer, before assigning KV slots.

    For decoupled layers, cached_draft contains (live node key, zero-based
    draft loop) pairs for that layer. This explicitly excludes rejected keys.
    """
    trusted = {r.position: r for r in plan.rows if r.trusted}
    spec = {r.position: r for r in plan.rows if not r.trusted}
    boundary = plan.base + len(trusted)
    private = set(cached_draft) if gate is not None else set()
    if gate is not None:
        ahead, behind = gate
        private.update((row.key, row.loop) for row in spec.values())
    views = {}
    for row in plan.rows:
        if row.trusted:
            views[row.id] = AttentionView(plan.phase, row.position + 1, (), True)
            continue
        loop = plan.phase
        prefix = min(row.position, boundary)
        tail = []
        own = gate is not None and (
            (ahead > 0 and row.loop - plan.phase >= ahead)
            or (behind > 0 and plan.phase - row.loop >= behind)
        )
        if own:
            loop = row.loop
            prefix = min(row.position, boundary if loop <= plan.phase else plan.base)
            for pos in range(prefix, row.position + 1):
                key = plan.lineage[pos - plan.base]
                fallback = trusted.get(pos) or spec.get(pos)
                if (key, loop) in private:
                    tail.append(TailKV(pos, (key, "spec"), loop))
                elif fallback is not None and (pos < row.position or fallback is row):
                    tail.append(TailKV(pos, fallback.id))
        else:
            tail.extend(TailKV(pos, spec[pos].id) for pos in range(prefix, row.position + 1) if pos in spec)
        views[row.id] = AttentionView(loop, prefix, tuple(tail), False, gate is not None)
    return views


def coda_views(plan):
    """Huginn uses transient coda KV until the final trusted phase."""
    due = tuple(row for row in plan.rows if row.readout is not None)
    trusted = {row.position: row for row in due if row.trusted}
    primary = {row.position: row for row in due if not row.trusted}
    primary.update(trusted)
    final = plan.phase + 1 == plan.depth
    boundary = plan.base + (len(trusted) if final else 0)
    out = {}
    for row in due:
        if final and row.trusted:
            out[row.id] = AttentionView(None, row.position + 1, (), True)
            continue
        prefix = min(row.position, boundary)
        tail = tuple(TailKV(pos, primary[pos].id) for pos in range(prefix, row.position) if pos in primary)
        out[row.id] = AttentionView(None, prefix, (*tail, TailKV(row.position, row.id)), False)
    return out


class LoopCacheCyclic:
    """The pinned batched decoder's contiguous trusted and speculative frontiers."""

    def __init__(self, request: Request, depth, draft_depth, *, width, interval, policy, margin, work_penalty):
        if not 1 <= draft_depth < depth or width < 1 or interval < 1:
            raise ValueError("Invalid cyclic LoopCache dimensions")
        if policy not in {"trusted", "spec", "depth", "depth_cost", "confidence", "confidence_cost", "cost"}:
            raise ValueError("Unknown cyclic LoopCache readout policy")
        if any(not isfinite(x) or x < 0 for x in (margin, work_penalty)) or request.sampling is not None:
            raise ValueError("Cyclic LoopCache requires greedy sampling and nonnegative thresholds")
        self.request, self.depth, self.draft = request, depth, draft_depth
        self.width, self.interval, self.policy = width, interval, policy
        self.margin, self.work_penalty = margin, work_penalty
        self.output = []
        self.frontier = []
        self.phase = 0
        self.stop = None
        self._next_id = 0
        self._last_verified = None
        self._planned = None

    def _append(self, token):
        self.output.append(token)
        if token in self.request.eos_ids:
            self.stop = "eos"
        elif len(self.output) == self.request.max_new_tokens:
            self.stop = "length"

    def _birth(self, token, parent, position):
        key = self.request.request_id, self._next_id
        self._next_id += 1
        return _Cell(key, parent, position, token)

    def start(self, first_token):
        if self.output or self.request.max_new_tokens < 1:
            raise ValueError("LoopCache requires a fresh request with output budget")
        self._append(first_token)
        if self.stop is None:
            self.frontier.append(self._birth(first_token, None, len(self.request.prompt)))

    def plan(self):
        if self.stop is not None or not self.frontier:
            raise ValueError("Cyclic LoopCache requires a live frontier")
        if self._planned is not None:
            return self._planned
        phase = self.phase
        final = phase + 1 == self.depth
        readout_tick = final or (phase + 1) % self.interval == 0
        if phase == 0:
            for cell in self.frontier:
                cell.trusted = True
                cell.merged = cell.spec_depth == 0
        rows = []
        for branch in ("trusted", "spec"):
            for i, cell in enumerate(self.frontier):
                if branch == "trusted":
                    if not cell.trusted:
                        continue
                    loop = phase
                else:
                    if cell.merged or cell.spec_depth == self.depth:
                        continue
                    loop = cell.spec_depth
                kind = None
                if readout_tick and loop + 1 >= self.draft:
                    kind = "target" if branch == "trusted" and final else "draft"
                old = self.frontier[i + 1].token if kind and i + 1 < len(self.frontier) else None
                rows.append(CyclicRow(cell.key, cell.parent, cell.position, cell.token, branch,
                                      loop, cell.fresh, kind, old))
        base = len(self.request.prompt) + len(self.output) - 1
        self._planned = CyclicPass(phase, self.depth, base, tuple(rows), tuple(cell.key for cell in self.frontier))
        return self._planned

    def _select(self, trusted, spec, spec_depth):
        if trusted is None:
            return spec
        if spec is None:
            return trusted
        if self.policy == "spec":
            return spec
        if self.policy in ("depth", "depth_cost"):
            return trusted if self.phase + 1 >= spec_depth else spec
        if self.policy in ("confidence", "confidence_cost"):
            return trusted if trusted.confidence >= spec.confidence else spec
        return trusted

    def step(self, plan, readouts):
        if plan is not self._planned or readouts.keys() != {r.id for r in plan.rows if r.readout}:
            raise ValueError("Cyclic readouts do not match the issued phase")
        self._planned = None
        frontier = self.frontier
        final = self.phase + 1 == self.depth
        active = {row.id for row in plan.rows}
        for cell in frontier:
            if cell.merged:
                cell.spec_depth = self.phase + 1
            elif (cell.key, "spec") in active:
                cell.spec_depth += 1
            cell.fresh = False
        work = sum((self.phase + 1 if c.trusted else 0) + (0 if c.merged else c.spec_depth)
                   for c in frontier)
        cut, replacement = len(frontier), None
        for i, cell in enumerate(frontier):
            work -= (self.phase + 1 if cell.trusted else 0) + (0 if cell.merged else cell.spec_depth)
            if i + 1 >= self.width or len(self.output) + i >= self.request.max_new_tokens:
                break
            trusted = readouts.get((cell.key, "trusted"))
            spec = trusted if cell.merged else readouts.get((cell.key, "spec"))
            exact = cell.trusted and final
            decision = trusted if exact else self._select(trusted, spec, cell.spec_depth)
            if decision is None:
                continue
            threshold = self.margin + (self.work_penalty * work if "cost" in self.policy else 0)
            if i + 1 == len(frontier) or (decision.token != frontier[i + 1].token
                                         and (exact or decision.advantage >= threshold)):
                cut, replacement = i, decision.token
                break
        retained = frontier[:cut + 1]
        if replacement is not None:
            parent = frontier[cut]
            retained.append(self._birth(replacement, parent.key, parent.position + 1))

        verified = []
        if final:
            for i, cell in enumerate(frontier):
                if not cell.trusted:
                    break
                token = readouts[cell.key, "trusted"].token
                verified.append(cell.key)
                self._last_verified = cell.key
                self._append(token)
                if self.stop is not None or i + 1 == len(frontier) or frontier[i + 1].token != token:
                    break
            retained = retained[len(verified):]
            for cell in retained:
                cell.trusted = False
            if not retained and verified and self.stop is None:
                parent = frontier[len(verified) - 1]
                retained.append(self._birth(self.output[-1], self._last_verified, parent.position + 1))
        self.frontier = retained if self.stop is None else []
        self.phase = (self.phase + 1) % self.depth
        discarded = {cell.key for cell in frontier}.difference(verified, (c.key for c in self.frontier))
        return Retention(tuple(verified), tuple(sorted(discarded)))
