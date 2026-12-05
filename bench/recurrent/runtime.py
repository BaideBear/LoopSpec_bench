"""Step independent requests through one recurrent batch executor."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Protocol

from .sampling import PositionSampling, SampleDraw


NodeKey = tuple[str, int]


@dataclass(frozen=True)
class Request:
    request_id: str
    prompt: tuple[int, ...]
    max_new_tokens: int
    eos_ids: frozenset[int] = frozenset()
    arrival_tick: int = 0
    sampling: PositionSampling | None = None

    def __post_init__(self):
        if not self.request_id or not self.prompt:
            raise ValueError("a request needs an ID and a nonempty token prompt")
        if self.max_new_tokens < 0 or self.arrival_tick < 0:
            raise ValueError("token budget and arrival tick must be nonnegative")


@dataclass(frozen=True)
class Prefill:
    request: Request
    total_depth: int
    draft_depths: tuple[int, ...]
    share_readout_cache: bool = False

    @classmethod
    def for_policy(cls, policy: Policy) -> Prefill:
        return cls(policy.request, policy.depth, policy.draft_depths,
                   getattr(policy, "share_readout_cache", False))

    @property
    def stored_readout_depths(self) -> tuple[int, ...]:
        if self.share_readout_cache:
            return (self.total_depth,)
        return (*self.draft_depths, self.total_depth)


@dataclass(frozen=True)
class PromptChunk:
    prefill: Prefill
    start: int
    stop: int

    @property
    def final(self):
        return self.stop == len(self.prefill.request.prompt)


@dataclass(frozen=True)
class Lane:
    key: NodeKey
    parent: NodeKey | None
    position: int
    token: int
    loop: int  # Zero-based index of the iteration to execute.
    readout: str | None = None
    topk: int = 1
    # A policy may advance an atomic cycle of several iterations. Executors
    # receive one-iteration lanes; readout is attached only to the final one.
    iterations: int = 1
    compare_token: int | None = None
    pack: bool = False
    sample: SampleDraw | None = None
    tree_pack: bool = False


@dataclass(frozen=True)
class Readout:
    token: int
    top: tuple[tuple[int, float], ...] = ()
    advantage: float | None = None


@dataclass(frozen=True)
class DeferredDraft:
    """A completed core step with an explicitly omitted optional draft head."""
    checkpoint: int

    def __post_init__(self):
        if type(self.checkpoint) is not int or self.checkpoint not in (1, 2):
            raise ValueError("Only optional Ouro R1/R2 draft readouts may be deferred")

    @property
    def token(self):
        raise ValueError("Deferred draft has no token; this policy must explicitly handle deferral")

    @property
    def top(self):
        raise ValueError("Deferred draft has no candidates; this policy must explicitly handle deferral")


@dataclass(frozen=True)
class Retention:
    # Commit the KV of a verified input node, not the KV of the token it predicts.
    verified: tuple[NodeKey, ...] = ()
    discarded: tuple[NodeKey, ...] = ()


class Executor(Protocol):
    def prefill(self, batch: tuple[Prefill, ...]) -> Mapping[str, Readout]: ...

    def advance(self, batch: tuple[Lane, ...]) -> Mapping[NodeKey, Readout | DeferredDraft]:
        """Run one iteration for all lanes. Return exactly the requested readouts."""
        ...

    def retain(self, retention: Retention) -> None: ...
    def close(self, request_id: str) -> None: ...


class Policy(Protocol):
    depth: int
    draft_depths: tuple[int, ...]
    request: Request
    output: list[int]
    stop: str | None

    def start(self, first_token: int) -> None: ...
    def plan(self) -> tuple[Lane, ...]: ...
    def step(self, lanes: tuple[Lane, ...], readouts: Mapping[NodeKey, Readout]) -> Retention: ...


class BatchPolicy(Protocol):
    """A scheduler that admits work against one snapshot of the active batch."""

    # An optional prepare(policies) -> Retention may discard speculative KV.
    # Runtime applies it before plan/advance allocates the next frontier. Exact
    # commits remain exclusively in the per-request policy's verification step.

    def plan(self, policies: tuple[Policy, ...]) -> tuple[tuple[Lane, ...], ...]: ...

    def observe(
        self, policies: tuple[Policy, ...], groups: tuple[tuple[Lane, ...], ...], elapsed: float,
    ) -> None: ...


@dataclass(frozen=True)
class RequestResult:
    tokens: tuple[int, ...]
    stop: str
    loop_steps: int
    loop_rows: int
    ttft_seconds: float | None
    request_seconds: float


@dataclass(frozen=True)
class RunResult:
    requests: dict[str, RequestResult]
    elapsed_seconds: float
    forwards: int
    mixed_forwards: int
    max_width: int
    max_forward_requests: int
    prefill_steps: int = 0
    interleaved_prefill_steps: int = 0
    max_prefill_tokens: int = 0
    scheduler_steps: int = 0
    coalesced_forwards: int = 0
    max_quiet_span: int = 1
    atomic_extra_forwards: int = 0
    atomic_bulk_windows: int = 0
    atomic_bulk_forwards: int = 0
    max_atomic_span: int = 1
    atomic_phases: int = 0


@dataclass
class _Active:
    policy: Policy
    first_at: float
    split: Callable[[tuple[Lane, ...]], tuple[tuple[Lane, ...], ...]] | None = None
    steps: int = 0
    rows: int = 0


class Runtime:
    def __init__(self, executor: Executor, max_active: int, max_rows: int, *, clock=None, quiet_window=1,
                 atomic_cycles=False):
        from time import perf_counter

        if max_active < 1 or max_rows < 1:
            raise ValueError("request and lane limits must be positive")
        self.executor = executor
        self.max_active = max_active
        self.max_rows = max_rows
        if type(quiet_window) is not int or quiet_window < 1:
            raise ValueError("Quiet window must be a positive integer")
        self.quiet_window = quiet_window
        if type(atomic_cycles) is not bool or (atomic_cycles and quiet_window != 1):
            raise ValueError('Atomic cycle reuse is separate from quiet scheduling')
        self.atomic_cycles = atomic_cycles
        self.clock = clock if clock is not None else perf_counter

    def run(
        self, requests: list[Request], make_policy: Callable[[Request], Policy],
        *, continuous: bool = False, on_complete: Callable[[Request, RequestResult], None] | None = None,
        on_followup: Callable[[Request, RequestResult], Request | None] | None = None,
        batch_policy: BatchPolicy | None = None, prefill_chunk_tokens: int | None = None,
    ) -> RunResult:
        """Queue completion-dependent turns ahead of unopened conversations."""
        seen_ids = {r.request_id for r in requests}
        if len(seen_ids) != len(requests):
            raise ValueError("duplicate request ID")
        if on_followup is not None and not continuous:
            raise ValueError("Completion-dependent turns require continuous scheduling")
        if self.quiet_window > 1 and (continuous or prefill_chunk_tokens is not None):
            raise ValueError("Quiet windows currently require fixed-batch, unchunked admission")
        if not continuous and (len(requests) > self.max_active or any(r.arrival_tick for r in requests)):
            raise ValueError("a fixed batch must fit max_active and arrive at tick zero")
        chunk_prefill = None
        if prefill_chunk_tokens is not None:
            chunk_prefill = getattr(self.executor, "prefill_chunks", None)
            if type(prefill_chunk_tokens) is not int or prefill_chunk_tokens < 1 or chunk_prefill is None:
                raise ValueError("Chunked prefill needs a positive token budget and a compatible executor")
        future = deque(sorted(requests, key=lambda r: r.arrival_tick))
        pending: deque[Request] = deque()
        followups: deque[Request] = deque()
        active: deque[_Active] = deque()
        prefilling: deque[tuple[Policy, Prefill, int]] = deque()
        opened: set[str] = set()
        arrived: dict[str, float] = {}
        results: dict[str, RequestResult] = {}
        started = self.clock()
        tick = forwards = mixed = max_width = max_forward_requests = 0
        prefill_steps = interleaved = max_prefill = 0
        scheduler_steps = coalesced_forwards = 0
        max_quiet_span = 1
        atomic_extra_forwards = atomic_bulk_windows = atomic_bulk_forwards = 0
        atomic_phases = 0
        max_atomic_span = 1

        def finish(r, reason, tokens=(), steps=0, rows=0, first_at=None):
            now = self.clock()
            begin = arrived[r.request_id]
            result = RequestResult(tuple(tokens), reason, steps, rows,
                                   None if first_at is None else first_at - begin, now - begin)
            results[r.request_id] = result
            if r.request_id in opened:
                self.executor.close(r.request_id)
                opened.remove(r.request_id)
            if on_complete is not None:
                on_complete(r, result)
            if on_followup is not None:
                later = on_followup(r, result)
                if later is not None:
                    if (not isinstance(later, Request) or later.request_id in seen_ids
                            or later.arrival_tick or not later.max_new_tokens):
                        raise ValueError("A follow-up needs a new ID, positive token budget and immediate arrival")
                    seen_ids.add(later.request_id)
                    arrived[later.request_id] = now
                    followups.append(later)

        try:
            while future or pending or followups or active or prefilling:
                if future and not (pending or followups or active or prefilling):
                    tick = max(tick, future[0].arrival_tick)
                # Timestamp arrivals once even if all decode slots are busy.
                while future:
                    if future[0].arrival_tick > tick:
                        break
                    r = future.popleft()
                    arrived[r.request_id] = self.clock()
                    pending.append(r)

                admitted = []
                while (pending or followups) and len(active) + len(admitted) + len(prefilling) < self.max_active:
                    if followups:
                        r = followups.popleft()
                    else:
                        r = pending.popleft()
                    if not r.max_new_tokens:
                        finish(r, "length")
                        continue
                    policy = make_policy(r)
                    if self.atomic_cycles and not getattr(policy, 'supports_atomic_core_reuse', False):
                        raise ValueError('Policy has not qualified atomic core reuse')
                    if policy.request != r:
                        raise ValueError("policy belongs to a different request")
                    if r.sampling is not None and (
                        not getattr(policy, "supports_position_sampling", False)
                        or not getattr(self.executor, "supports_position_sampling", False)
                    ):
                        raise ValueError("Position sampling requires a compatible policy and executor")
                    admitted.append(policy)

                ready = admitted
                readouts = None
                if chunk_prefill is not None:
                    prefilling.extend((p, Prefill.for_policy(p), 0) for p in admitted)
                    remaining, chunks, ready = prefill_chunk_tokens, [], []
                    while prefilling and remaining:
                        p, prefill, start = prefilling.popleft()
                        stop = min(len(p.request.prompt), start + remaining)
                        remaining -= stop - start
                        chunk = PromptChunk(prefill, start, stop)
                        chunks.append(chunk)
                        if chunk.final:
                            ready.append(p)
                        else:
                            prefilling.appendleft((p, prefill, stop))
                    if chunks:
                        opened.update(c.prefill.request.request_id for c in chunks)
                        readouts = chunk_prefill(tuple(chunks))
                        prefill_steps += 1
                        interleaved += bool(active)
                        max_prefill = max(max_prefill, prefill_chunk_tokens - remaining)
                elif admitted:
                    prefills = tuple(Prefill.for_policy(p) for p in admitted)
                    opened.update(p.request.request_id for p in prefills)
                    readouts = self.executor.prefill(prefills)
                if readouts is not None:
                    if readouts.keys() != {p.request.request_id for p in ready}:
                        raise ValueError("executor returned the wrong prefill results")
                    first_at = self.clock()
                    for p in ready:
                        p.start(readouts[p.request.request_id].token)
                        if p.stop is None:
                            active.append(_Active(p, first_at, getattr(p, "split_frontier", None)))
                        else:
                            finish(p.request, p.stop, p.output, first_at=first_at)

                if not active:
                    if prefilling:
                        tick += 1
                    continue

                selected: list[tuple[_Active, tuple[Lane, ...]]] = []
                lanes: list[Lane] = []
                partitions = {}
                if batch_policy is None:
                    # Admission and commit are atomic even when a policy has
                    # to forward its causal groups in separate phases.
                    forward_width = 0
                    while active:
                        state = active[0]
                        group = state.policy.plan()
                        parts = state.split(group) if state.split is not None else ()
                        if parts and (len(parts) < 2 or not all(parts)
                                      or tuple(lane for part in parts for lane in part) != group):
                            raise ValueError("frontier split must preserve ordered, nonempty parts")
                        width = max(map(len, parts)) if parts else len(group)
                        if not width or width > self.max_rows:
                            raise ValueError("request frontier is empty or exceeds the lane limit")
                        if forward_width + width > self.max_rows:
                            break
                        active.popleft()
                        if parts:
                            partitions[len(selected)] = parts
                        selected.append((state, group))
                        lanes.extend(group)
                        forward_width += width
                else:
                    pass_started = self.clock()
                    policies = tuple(state.policy for state in active)
                    prepare = getattr(batch_policy, "prepare", None)
                    if prepare is not None:
                        retention = prepare(policies)
                        if not isinstance(retention, Retention):
                            raise ValueError("Batch preparation must return a Retention")
                        discarded_set = set(retention.discarded)
                        ids = {p.request.request_id for p in policies}
                        if (retention.verified
                                or len(discarded_set) != len(retention.discarded)
                                or any(key[0] not in ids for key in retention.discarded)
                                or any(getattr(p, "root", None) in discarded_set for p in policies)):
                            raise ValueError("Batch preparation may only discard speculative nodes of active requests")
                        if retention.discarded:
                            self.executor.retain(retention)
                    groups = batch_policy.plan(policies)
                    if len(groups) != len(policies) or not any(groups):
                        raise ValueError("batch policy must plan one frontier per request and make progress")
                    for group in groups:
                        state = active.popleft()
                        if group:
                            selected.append((state, group))
                            lanes.extend(group)
                        else:
                            active.append(state)
                    if len(lanes) > self.max_rows or any(lane.iterations != 1 for lane in lanes):
                        raise ValueError("batch policy requires one unsplit, single-iteration forward")
                for state, group in selected:
                    request_id = state.policy.request.request_id
                    if any(lane.key[0] != request_id or
                           (lane.parent is not None and lane.parent[0] != request_id)
                           for lane in group):
                        raise ValueError("request frontier contains a foreign lane or parent")

                if len({lane.key for lane in lanes}) != len(lanes):
                    raise ValueError("duplicate lane in recurrent batch")
                quiet_span = 1
                # Every live request must participate: no change to fairness,
                # arrival semantics or causal partitions is permitted here.
                if (self.quiet_window > 1 and not active and not partitions
                        and all(lane.iterations == 1 for lane in lanes)
                        and all(hasattr(s.policy, "quiet_horizon") for s, _ in selected)):
                    limit = self.quiet_window
                    if batch_policy is not None:
                        guard = getattr(batch_policy, "quiet_horizon", None)
                        limit = guard(policies, groups, limit) if guard is not None else 1
                    if limit > 1:
                        quiet_span = min(s.policy.quiet_horizon(g, limit) for s, g in selected)
                scheduler_steps += 1
                coalesced_forwards += quiet_span - 1
                max_quiet_span = max(max_quiet_span, quiet_span)
                strides = [quiet_span if quiet_span > 1 else group[0].iterations for _, group in selected]
                if quiet_span == 1 and any(stride < 1 or any(lane.iterations != stride for lane in group)
                                          for stride, (_, group) in zip(strides, selected)):
                    raise ValueError("request frontier must have one positive cycle stride")
                phases = [(lanes, strides)]
                if partitions:
                    # Complete every iteration of an earlier chain before
                    # admitting its descendants. Requests have disjoint KV.
                    phases = []
                    for index in range(max(map(len, partitions.values()))):
                        phase_lanes, phase_strides = [], []
                        for slot, ((_, group), stride) in enumerate(zip(selected, strides)):
                            parts = partitions.get(slot, (group,))
                            if index < len(parts):
                                phase_lanes.extend(parts[index])
                                phase_strides.append(stride)
                        phases.append((phase_lanes, phase_strides))
                readouts = {}
                if self.atomic_cycles:
                    # Keep each causal phase in its original order. A phase
                    # boundary costs a real forward even when stride is one.
                    atomic_phases += len(phases)
                    atomic_extra_forwards += len(phases) - 1
                for phase_lanes, phase_strides in phases:
                    offsets = max(phase_strides)
                    bulk = (getattr(self.executor, 'advance_quiet', None)
                            if getattr(self.executor, 'quiet_execution_mode', None) else None)
                    if quiet_span > 1 and bulk is not None:
                        result = bulk(tuple(phase_lanes), quiet_span)
                        if result.keys():
                            raise ValueError('Quiet executor returned unexpected readouts')
                        forwards += quiet_span
                        forward_requests = len(phase_strides)
                        mixed += quiet_span * (forward_requests > 1)
                        max_forward_requests = max(max_forward_requests, forward_requests)
                        max_width = max(max_width, len(phase_lanes))
                        continue
                    if self.atomic_cycles:
                        atomic_extra_forwards += offsets - 1
                    offset = 0
                    while offset < offsets:
                        if quiet_span > 1:
                            # Interior quiet frames carry no readout/sample.
                            # Avoid a temporary stride clone and dataclass field
                            # introspection for every row on every core call.
                            batch = tuple(phase_lanes) if offset == 0 else tuple(
                                Lane(lane.key, lane.parent, lane.position, lane.token, lane.loop+offset,
                                     topk=lane.topk, compare_token=lane.compare_token,
                                     pack=lane.pack, tree_pack=lane.tree_pack)
                                for lane in phase_lanes)
                        elif offsets == 1:
                            batch = tuple(phase_lanes)
                        else:
                            batch = tuple(
                                replace(lane, loop=lane.loop + offset, iterations=1,
                                        readout=lane.readout if offset + 1 == lane.iterations else None,
                                        sample=lane.sample if offset + 1 == lane.iterations else None)
                                for lane in phase_lanes if offset < lane.iterations
                            )
                        span = 1
                        if self.atomic_cycles and bulk is not None:
                            # Stop before a width change or any policy readout;
                            # the executor also stops at physical coda writes.
                            limit = min(lane.iterations-offset-(lane.readout is not None or lane.sample is not None)
                                        for lane in phase_lanes if offset < lane.iterations)
                            horizon = getattr(self.executor, 'atomic_quiet_horizon', None)
                            if limit > 1 and horizon is not None:
                                span = horizon(batch, limit)
                                if type(span) is not int or not 1 <= span <= limit:
                                    raise ValueError('Invalid atomic core reuse horizon')
                        if span > 1:
                            result = bulk(batch, span)
                            atomic_bulk_windows += 1
                            atomic_bulk_forwards += span
                            max_atomic_span = max(max_atomic_span, span)
                        else:
                            result = self.executor.advance(batch)
                        if result.keys() != {lane.key for lane in batch if lane.readout is not None}:
                            raise ValueError("executor returned the wrong decode results")
                        readouts.update(result)
                        forwards += span
                        forward_requests = sum(offset < stride for stride in phase_strides)
                        mixed += span * (forward_requests > 1)
                        max_forward_requests = max(max_forward_requests, forward_requests)
                        max_width = max(max_width, len(batch))
                        offset += span
                verified = []
                discarded = []
                completed = []
                for slot, (stride, (state, group)) in enumerate(zip(strides, selected)):
                    p = state.policy
                    local = {lane.key: readouts[lane.key] for lane in group if lane.readout is not None}
                    delta = p.step_quiet(group, quiet_span) if quiet_span > 1 else p.step(group, local)
                    if any(key[0] != p.request.request_id for key in (*delta.verified, *delta.discarded)):
                        raise ValueError("request retention contains a foreign node")
                    verified.extend(delta.verified)
                    discarded.extend(delta.discarded)
                    state.steps += stride * (len(partitions[slot]) if slot in partitions else 1)
                    state.rows += len(group) * stride
                    if p.stop is None:
                        active.append(state)
                    else:
                        completed.append(state)
                self.executor.retain(Retention(tuple(verified), tuple(discarded)))
                if batch_policy is not None:
                    if quiet_span > 1:
                        batch_policy.account_quiet(policies, groups, quiet_span - 1)
                    batch_policy.observe(policies, groups, self.clock() - pass_started)
                for state in completed:
                    p = state.policy
                    finish(p.request, p.stop, p.output, state.steps, state.rows, state.first_at)
                tick += 1
        finally:
            for request_id in sorted(opened):
                self.executor.close(request_id)
        return RunResult(results, self.clock() - started, forwards, mixed, max_width, max_forward_requests,
                         prefill_steps, interleaved, max_prefill, scheduler_steps,
                         coalesced_forwards, max_quiet_span, atomic_extra_forwards,
                         atomic_bulk_windows, atomic_bulk_forwards, max_atomic_span, atomic_phases)
