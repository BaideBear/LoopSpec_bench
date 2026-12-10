"""Greedy PackLoop chains with fixed-cadence and batch-wide EOQ admission."""
from dataclasses import dataclass
from itertools import groupby, islice
from math import isfinite, sqrt
from typing import Callable

from .copyloop import lookup_continuation
from .runtime import Lane, NodeKey, Request, Retention


@dataclass(slots=True)
class _Cell:
    key: NodeKey
    parent: NodeKey | None
    position: int
    token: int
    completed: int = 0


class _Chain:
    """One linear speculative path; a deeper readout can replace its tail."""

    def __init__(self, request, depth, draft_depth, *, packed, copy_proposals, screen_all):
        if not 1 <= draft_depth < depth:
            raise ValueError("Invalid PackLoop draft depth")
        self.request, self.depth, self.draft_depth = request, depth, draft_depth
        self.draft_depths = tuple(range(draft_depth, depth)) if screen_all else (draft_depth,)
        self.packed = packed
        self.copy_proposals = copy_proposals
        self.output = []
        self.stop = None
        self.frontier = []
        self.rejected_depths = ()
        self._next_id = 0
        self.last_input = len(request.prompt) + request.max_new_tokens - 2

    def _append(self, token):
        self.output.append(token)
        if token in self.request.eos_ids:
            self.stop = "eos"
        elif len(self.output) == self.request.max_new_tokens:
            self.stop = "length"

    def _birth(self, token, parent):
        position = len(self.request.prompt) if parent is None else parent.position + 1
        if position <= self.last_input:
            key = self.request.request_id, self._next_id
            self._next_id += 1
            self.frontier.append(_Cell(key, None if parent is None else parent.key, position, token))

    def _extend_shallow(self, width):
        if not self.copy_proposals or not self.frontier or self.frontier[-1].completed:
            return
        available = 0
        for cell in reversed(self.frontier):
            if cell.completed:
                break
            available += 1
        limit = min(width - available, self.last_input - self.frontier[-1].position)
        if limit <= 0:
            return
        committed_before_frontier = self.frontier[0].position - len(self.request.prompt)
        context = (self.request.prompt + tuple(self.output[:committed_before_frontier])
                   + tuple(cell.token for cell in self.frontier))
        for token in lookup_continuation(context, limit):
            self._birth(token, self.frontier[-1])

    def start(self, first_token):
        if self.output or not self.request.max_new_tokens:
            raise ValueError("PackLoop requires a fresh request with output budget")
        self._append(first_token)
        if self.stop is None:
            self._birth(first_token, None)

    def _rows(self):
        return groupby(self.frontier, lambda cell: cell.completed)

    def _row(self, loop, group, width):
        end = loop + 1
        role = "target" if end == self.depth else "draft" if end in self.draft_depths else None
        return [Lane(cell.key, cell.parent, cell.position, cell.token, loop, role, topk=0, pack=self.packed)
                for cell in islice(group, width)]

    def step(self, lanes, readouts):
        self.rejected_depths = ()
        planned = {lane.key: lane for lane in lanes}
        old = {cell.key for cell in self.frontier if cell.completed or cell.key in planned}
        for cell in self.frontier:
            if cell.key in planned:
                cell.completed += 1
        verified = []
        for i, cell in enumerate(self.frontier):
            if cell.key not in readouts:
                continue
            token = readouts[cell.key].token
            if planned[cell.key].readout == "target":
                if i != len(verified):
                    raise RuntimeError("PackLoop received target endpoints out of order")
                self._append(token)
                verified.append(cell.key)
                if self.stop is not None:
                    self.frontier.clear()
                    break
            successor = self.frontier[i + 1] if i + 1 < len(self.frontier) else None
            if successor is None or successor.token != token:
                self.rejected_depths = tuple(removed.completed for removed in self.frontier[i + 1:])
                del self.frontier[i + 1:]
                self._birth(token, cell)
                break  # A rejected descendant's readout cannot affect the new path.
        if verified:
            del self.frontier[:len(verified)]
        discarded = old.difference(verified, (cell.key for cell in self.frontier))
        return Retention(tuple(verified), tuple(sorted(discarded)))


class PackLoopFixed(_Chain):
    """Fixed-cadence control; only the layout changes between packed and split."""

    def __init__(self, request, depth, draft_depth, *, width=8, block=8, cadence=3, packed=True,
                 copy_proposals=True, screen_all=True):
        if not 1 <= cadence <= block or width < 1:
            raise ValueError("Invalid PackLoop width or cadence")
        super().__init__(request, depth, draft_depth, packed=packed,
                         copy_proposals=copy_proposals, screen_all=screen_all)
        self.width, self.block, self.cadence = width, block, cadence

    def start(self, first_token):
        super().start(first_token)
        self._extend_shallow(self.width)

    def plan(self):
        lanes, held = [], []
        for loop, group in self._rows():
            cap = self.width if loop < self.draft_depth or self.cadence == 1 else self.block
            row = self._row(loop, group, cap)
            if loop == self.draft_depth and len(row) < self.cadence:
                held = row
            else:
                lanes.extend(row)
        return tuple(lanes or held)

    def step(self, lanes, readouts):
        retention = super().step(lanes, readouts)
        self._extend_shallow(self.width)
        return retention


class _AdaptiveChain(_Chain):
    def plan(self):
        raise ValueError("Adaptive PackLoop requires batch-wide admission")

    def plan_admitted(self, width, block, admit_first_deep):
        return tuple(
            lane
            for loop, group in self._rows()
            if loop != self.draft_depth or admit_first_deep
            for lane in self._row(loop, group, width if loop < self.draft_depth else block)
        )


@dataclass(frozen=True, slots=True)
class Admission:
    pipeline: bool
    width: int
    mean_backlog: float
    threshold: float | None
    admit_first_deep: bool
    release: str
    active_requests: int
    fn_seconds: float
    fw_seconds: float
    mean_pass_seconds: float | None


class PackLoopEOQ:
    """Algorithm 1, with offline attention costs for the execution backend.

    The cost function receives the active context lengths and current shallow
    row width. It returns (F_n, F_w) for the whole batch, in seconds, without
    doing GPU work in plan(). With a device sample source, host wall time is
    never used for tau, including while waiting for the first GPU sample.
    """

    def __init__(
        self, depth: int, draft_depth: int, attention_cost: Callable[[tuple[int, ...], int], tuple[float, float]],
        *, narrow_at: int, wide_width: int = 8, narrow_width: int = 3, block: int = 8,
        packed: bool = True, copy_proposals: bool = True, screen_all: bool = True,
        device_pass_times: Callable[[], tuple[float, ...]] | None = None,
        on_admission: Callable[[Admission], None] | None = None,
    ):
        if not 1 <= draft_depth < depth or not 1 <= narrow_width <= wide_width or min(narrow_at, block) < 1:
            raise ValueError("Invalid PackLoop EOQ schedule")
        self.depth, self.draft_depth, self.attention_cost = depth, draft_depth, attention_cost
        self.narrow_at, self.wide_width, self.narrow_width, self.block = narrow_at, wide_width, narrow_width, block
        self.packed, self.copy_proposals, self.screen_all = packed, copy_proposals, screen_all
        self.device_pass_times = device_pass_times
        self.on_admission = on_admission
        self.tick = 0
        self.arrival_rate = 1.0
        self.mean_pass_seconds = None
        self.computed = [30.0] * (depth - draft_depth)
        self.rejected = [3.0] * (depth - draft_depth)
        self.ready_since: dict[NodeKey, int] = {}
        self.last: Admission | None = None

    def make_policy(self, request: Request):
        return _AdaptiveChain(request, self.depth, self.draft_depth, packed=self.packed,
                              copy_proposals=self.copy_proposals, screen_all=self.screen_all)

    @property
    def max_cells_per_request(self):
        return self.draft_depth * self.wide_width + (self.depth - self.draft_depth) * max(
            self.block, self.wide_width)

    def plan(self, policies):
        width = self.narrow_width if len(policies) >= self.narrow_at else self.wide_width
        contexts = tuple(len(p.request.prompt) + len(p.output) - 1 for p in policies)
        for p in policies:
            p._extend_shallow(width)
        ready = {
            cell.key: self.ready_since.get(cell.key, self.tick)
            for p in policies for cell in p.frontier if cell.completed == self.draft_depth
        }
        self.ready_since = ready
        backlog = len(ready) / len(policies)
        fn, fw = self.attention_cost(contexts, width)
        if not isfinite(fn) or not isfinite(fw) or min(fn, fw) < 0:
            raise ValueError("Expected finite nonnegative PackLoop attention costs in seconds")
        tau = self.mean_pass_seconds
        pipeline = tau is None or fn / tau < 0.4
        threshold = None
        if pipeline:
            admit, release = True, "pipeline"
        else:
            kappa = sum(rejected / computed if computed else 0.0
                        for rejected, computed in zip(self.rejected, self.computed, strict=True))
            threshold = sqrt(2 * self.arrival_rate * fw / (max(kappa, 1e-9) * tau))
            if all(p.frontier[-1].position == p.last_input for p in policies):
                admit, release = True, "tail"
            elif backlog >= threshold:
                admit, release = True, "backlog"
            elif ready and self.tick - min(ready.values()) > 2 * max(threshold, 1) / max(self.arrival_rate, 1e-9):
                admit, release = True, "wait"
            else:
                admit, release = False, "hold"
        deep_width = width if pipeline else self.block
        groups = tuple(p.plan_admitted(width, deep_width, admit) for p in policies)
        if not any(groups) and not admit:
            # No pass can elapse while every request is waiting at the gate.
            admit, release = True, "idle"
            groups = tuple(p.plan_admitted(width, deep_width, True) for p in policies)
        self.last = Admission(pipeline, width, backlog, threshold, admit, release, len(policies), fn, fw, tau)
        if self.on_admission is not None:
            self.on_admission(self.last)
        return groups

    def observe(self, policies, groups, elapsed):
        samples = (elapsed,) if self.device_pass_times is None else self.device_pass_times()
        if any(not isfinite(sample) or sample <= 0 for sample in samples):
            raise ValueError("PackLoop pass time must be finite and positive")
        first = self.draft_depth
        computed = [0] * len(self.computed)
        rejected = [0] * len(self.rejected)
        for p, group in zip(policies, groups, strict=True):
            if not group:
                continue
            for lane in group:
                if lane.loop >= first:
                    computed[lane.loop - first] += 1
            for depth in p.rejected_depths:
                for i in range(depth - first):
                    rejected[i] += 1
        self.arrival_rate = 0.97 * self.arrival_rate + 0.03 * computed[0] / len(policies)
        for i, (n, lost) in enumerate(zip(computed, rejected, strict=True)):
            self.computed[i] = 0.998 * self.computed[i] + n
            self.rejected[i] = 0.998 * self.rejected[i] + lost
        for sample in samples:
            tau = self.mean_pass_seconds
            self.mean_pass_seconds = sample if tau is None else 0.95 * tau + 0.05 * sample
        self.tick += 1
