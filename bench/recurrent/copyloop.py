"""Resumable greedy CopyLoop with grouped, same-iteration lookup chains."""
from dataclasses import dataclass

from .draft_portfolio import copy_length
from .runtime import Lane, NodeKey, Request, Retention

_NATIVE_SINGLE_ADMISSION_CAP = 80


def match_width(context, max_width=4):
    """Width of the longest suffix that occurred earlier in the context."""
    for width in range(min(max_width, len(context)), 0, -1):
        suffix = context[-width:]
        for start in range(len(context) - width - 1, -1, -1):
            if context[start:start + width] == suffix:
                return width
    return 0


def lookup_continuation(context, limit):
    """Copy after the latest occurrence of the longest suffix of width 1..4."""
    for width in range(min(4, len(context)), 0, -1):
        suffix = context[-width:]
        for start in range(len(context) - width - 1, -1, -1):
            end = start + width
            if context[start:end] == suffix:
                return context[end:end + limit]
    return ()


@dataclass(slots=True)
class _CopyRow:
    key: NodeKey
    parent: NodeKey | None
    token: int
    q1: int | None = None
    copy_width: int = 0
    copy_index: int = 0


@dataclass(slots=True)
class _Chain:
    identity: int
    parent: int | None
    prefix: tuple[int, ...]
    rows: list[_CopyRow]
    depth: int = 0


class CopyLoop:
    supports_atomic_core_reuse = True

    def __init__(self, request: Request, depth: int, stride: int, second_step: int | None = None,
                 *, chain_k: int = 6, width_cap: int = 80, shallow_truncate: bool = True,
                 length_fn=None):
        if not 1 <= stride <= depth or depth % stride:
            raise ValueError("CopyLoop stride must be a positive divisor of target depth")
        if second_step is not None and not 1 < second_step < depth // stride:
            raise ValueError("CopyLoop q2 must be between q1 and the target")
        if chain_k < 1 or width_cap < 1:
            raise ValueError("CopyLoop requires positive chain and width limits")
        if length_fn is not None and not callable(length_fn):
            raise ValueError("CopyLoop length_fn must be callable")
        self.request, self.depth, self.stride = request, depth, stride
        self.second_depth = stride * second_step if second_step is not None else None
        self.draft_depths = tuple(d for d in (stride, self.second_depth) if d is not None and d < depth)
        self.chain_k, self.width_cap, self.shallow_truncate = chain_k, width_cap, shallow_truncate
        self.length_fn = length_fn
        self.output: list[int] = []
        self.stop: str | None = None
        self.groups: list[_Chain] = []
        self._next_row = self._next_group = 0
        self.truncations = self.overflow_events = 0
        self.serialized_frontiers = 0

    @property
    def max_rows(self):
        # Unsplit frontiers are bounded by width_cap; a serialized phase is
        # one intact chain, whose length can exceed a deliberately small cap.
        return max(self.width_cap, self.chain_k + 1)

    def _append(self, token):
        self.output.append(token)
        if token in self.request.eos_ids:
            self.stop = "eos"
        elif len(self.output) == self.request.max_new_tokens:
            self.stop = "length"

    def _birth(self, prefix, token, parent=None, parent_group=None, live=0):
        context = self.request.prompt + prefix + (token,)
        limit = self.chain_k if self.length_fn is None else self.length_fn(context)
        if type(limit) is not int or not 0 <= limit <= self.chain_k:
            raise ValueError("CopyLoop length_fn returned an invalid copy length")
        width = match_width(context)
        tokens = ((token,) + lookup_continuation(context, limit))[:self.request.max_new_tokens - len(prefix)]
        cap = _NATIVE_SINGLE_ADMISSION_CAP if self.second_depth is None else self.width_cap
        if (self.second_depth is None or self.shallow_truncate) and live + len(tokens) > cap:
            if self.second_depth is None and live >= cap:
                raise RuntimeError("no room for mandatory CopyLoop draft row")
            self.overflow_events += 1
            tokens = tokens[:1]
        rows = []
        for index, value in enumerate(tokens):
            key = self.request.request_id, self._next_row
            self._next_row += 1
            rows.append(_CopyRow(key, parent, value, copy_width=width, copy_index=index))
            parent = key
        chain = _Chain(self._next_group, parent_group, prefix, rows)
        self._next_group += 1
        return chain
    def start(self, first_token):
        if self.output or not self.request.max_new_tokens:
            raise ValueError("CopyLoop requires a fresh request with output budget")
        self._append(first_token)
        if self.stop is None:
            self.groups = [self._birth((), first_token)]

    def plan(self):
        lanes = []
        for group in self.groups:
            end = group.depth + self.stride
            role = "target" if end == self.depth else "draft" if end in self.draft_depths else None
            position = len(self.request.prompt) + len(group.prefix)
            lanes.extend(Lane(row.key, row.parent, position + index, row.token, group.depth,
                              role, topk=0, iterations=self.stride)
                         for index, row in enumerate(group.rows))
        return tuple(lanes)

    def split_frontier(self, lanes):
        if len(lanes) <= self.width_cap or len(self.groups) == 1:
            return ()
        parts, start = [], 0
        for chain in self.groups:
            end = start + len(chain.rows)
            parts.append(lanes[start:end])
            start = end
        return tuple(parts)

    def step(self, lanes, readouts):
        self.serialized_frontiers += len(lanes) > self.width_cap
        old = {lane.key for lane in lanes}
        following, children, verified = [], [], []
        terminal = None
        for group in self.groups:
            group.depth += self.stride
            if group.depth == self.depth:
                if terminal is not None:
                    raise RuntimeError("multiple CopyLoop chains reached target depth")
                terminal = group
                continue
            if group.depth in self.draft_depths:
                if self.shallow_truncate and group.depth == self.stride:
                    keep = next((i + 1 for i, (left, right) in enumerate(zip(group.rows, group.rows[1:]))
                                 if readouts[left.key].token != right.token), len(group.rows))
                    self._observe_copy(group, keep)
                    group.rows = group.rows[:keep]
                    self.truncations += 1
                last = group.rows[-1]
                token = readouts[last.key].token
                if group.depth == self.stride or token != last.q1:
                    if group.depth == self.stride:
                        last.q1 = token
                    prefix = group.prefix + tuple(row.token for row in group.rows)
                    if len(prefix) < self.request.max_new_tokens:
                        live = (sum(len(active.rows) for active in self.groups if active.depth < self.depth) +
                                sum(len(child.rows) for child in children))
                        children.append(self._birth(prefix, token, last.key, group.identity, live))
            following.append(group)
        following.extend(children)

        if terminal is not None:
            if len(terminal.prefix) + 1 != len(self.output):
                raise RuntimeError("CopyLoop attempted to commit out of order")
            mismatch = False
            for index, row in enumerate(terminal.rows):
                token = readouts[row.key].token
                verified.append(row.key)
                self._append(token)
                mismatch = index + 1 < len(terminal.rows) and token != terminal.rows[index + 1].token
                if self.stop is not None or mismatch:
                    break
            if self.stop is not None:
                following = []
            else:
                selected = None if mismatch else next(
                    (child for child in following
                     if child.parent == terminal.identity and child.rows[0].token == token), None,
                )
                if selected is None:
                    live = sum(len(active.rows) for active in following) if self.second_depth is not None else 0
                    selected = self._birth(tuple(self.output[:-1]), token, row.key, terminal.identity, live)
                    following.append(selected)
                live_groups = {selected.identity}
                # Chains are stored in birth order, so parents precede descendants.
                for child in following:
                    if child.parent in live_groups:
                        live_groups.add(child.identity)
                following = [child for child in following if child.identity in live_groups]
        self.groups = following
        discarded = old.difference(verified, (row.key for group in following for row in group.rows))
        return Retention(tuple(verified), tuple(sorted(discarded)))

    def _observe_copy(self, group, keep):
        """Hook for policies that learn copy survival from shallow screening."""


class AdaptiveCopyLoop(CopyLoop):
    """Copy length chosen by expected accepted tokens minus row price."""

    def __init__(self, request: Request, depth: int, stride: int, second_step: int | None = None,
                 *, price: float = 0.25, max_copy: int = 8, width_cap: int = 80,
                 shallow_truncate: bool = True):
        if type(max_copy) is not int or not 1 <= max_copy <= 8:
            raise ValueError("Adaptive copy length must be in 1..8")
        super().__init__(
            request, depth, stride, second_step, chain_k=max_copy, width_cap=width_cap,
            shallow_truncate=shallow_truncate,
            length_fn=lambda context: copy_length(match_width(context), self.copy_price, max_copy),
        )
        self.copy_price = price
        self.max_copy = max_copy


class OnlineAdaptiveCopyLoop(AdaptiveCopyLoop):
    """Adaptive copy length whose survival curve is updated by screening."""

    def __init__(self, request: Request, depth: int, stride: int, second_step: int | None = None,
                 *, price: float = 0.25, max_copy: int = 8, prior_strength: int = 8,
                 width_cap: int = 80, shallow_truncate: bool = True):
        if type(prior_strength) is not int or prior_strength < 1:
            raise ValueError("Online copy survival needs a positive prior strength")
        self.prior_strength = prior_strength
        self.copy_counts = {}
        super().__init__(request, depth, stride, second_step, price=price, max_copy=max_copy,
                         width_cap=width_cap, shallow_truncate=shallow_truncate)
        self.length_fn = lambda context: copy_length(
            match_width(context), self.copy_price, self.max_copy, self.copy_survival)

    def copy_survival(self, width, length):
        from .draft_portfolio import copy_survival as prior

        successes, attempts = self.copy_counts.get((width, length), (0, 0))
        return ((prior(width, length) * self.prior_strength + successes)
                / (self.prior_strength + attempts))

    def _observe_copy(self, group, keep):
        for row in group.rows[1:]:
            if not row.copy_index:
                continue
            key = (row.copy_width, row.copy_index)
            successes, attempts = self.copy_counts.get(key, (0, 0))
            self.copy_counts[key] = (successes + int(row.copy_index < keep), attempts + 1)


class CopyPriceAllocator:
    """Assign a copy price from the request's own initial suffix evidence."""

    def __init__(self, depth, draft, *, strong_price=0.10, medium_price=0.25, weak_price=0.50):
        if not all(0 <= p <= 1 for p in (strong_price, medium_price, weak_price)):
            raise ValueError("Copy prices must be in [0, 1]")
        self.depth, self.draft = depth, draft
        self.prices = dict(strong=strong_price, medium=medium_price, weak=weak_price)
        self.assigned = {}

    def price(self, request):
        width = match_width(request.prompt)
        return self.prices["strong"] if width >= 4 else (
            self.prices["medium"] if width == 3 else self.prices["weak"])

    def make_policy(self, request):
        policy = AdaptiveCopyLoop(request, self.depth, self.draft, price=self.price(request))
        self.assigned[request.request_id] = policy.copy_price
        return policy
