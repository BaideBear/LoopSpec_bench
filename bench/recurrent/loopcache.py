"""Greedy LoopCache Method 1: dynamic updates with independent per-depth KV."""
from dataclasses import dataclass
from math import isfinite

from .runtime import Lane, NodeKey, Request, Retention


@dataclass(slots=True)
class _Entry:
    key: NodeKey
    parent: NodeKey | None
    position: int
    token: int
    completed: int = 0


class LoopCacheDynamic:
    """The full-width `margin` (Ouro) and `always` (Huginn) native presets."""

    # Huginn's attention-bearing coda uses one position cache, unlike the core.
    share_readout_cache = True

    def __init__(self, request: Request, depth: int, draft_depth: int, *, margin: float | None = 0.125):
        if not 1 <= draft_depth < depth:
            raise ValueError("LoopCache draft depth must be inside the recurrent stack")
        if margin is not None and (not isfinite(margin) or margin < 0):
            raise ValueError("LoopCache margin must be finite and nonnegative")
        self.request, self.depth = request, depth
        self.draft_depths = tuple(range(draft_depth, depth))
        self.margin = margin
        self.width = min((depth + draft_depth - 1) // draft_depth + 1, max(2, request.max_new_tokens))
        self.frontier: list[_Entry] = []
        self.output: list[int] = []
        self.stop: str | None = None
        self._next_id = 0
        self.dynamic_replacements = self.target_replacements = 0

    def _append(self, token):
        self.output.append(token)
        if token in self.request.eos_ids:
            self.stop = "eos"
        elif len(self.output) == self.request.max_new_tokens:
            self.stop = "length"

    def _birth(self, token, parent=None):
        key = self.request.request_id, self._next_id
        self._next_id += 1
        return _Entry(key, None if parent is None else parent.key,
                      len(self.request.prompt) if parent is None else parent.position + 1, token)

    def start(self, first_token):
        if self.output or not self.request.max_new_tokens:
            raise ValueError("LoopCache requires a fresh request with output budget")
        self._append(first_token)
        if self.stop is None:
            self.frontier.append(self._birth(first_token))

    def plan(self):
        result = []
        for i, row in enumerate(self.frontier):
            end = row.completed + 1
            role = "target" if end == self.depth else "draft" if end in self.draft_depths else None
            compare = (self.frontier[i + 1].token
                       if role == "draft" and self.margin is not None and i + 1 < len(self.frontier)
                       else None)
            result.append(Lane(row.key, row.parent, row.position, row.token, row.completed, role,
                               topk=0, compare_token=compare))
        return tuple(result)

    def step(self, lanes, readouts):
        old = {row.key for row in self.frontier}
        for row in self.frontier:
            row.completed += 1
        # Native Method 1 chooses the earliest cut, not the highest-margin one.
        for i, (row, lane) in enumerate(zip(self.frontier, lanes, strict=True)):
            if lane.readout is None or i + 1 >= self.width or len(self.output) + i >= self.request.max_new_tokens:
                continue
            decision = readouts[row.key]
            if i + 1 < len(self.frontier):
                if decision.token == self.frontier[i + 1].token:
                    continue
                if lane.readout == "draft" and self.margin is not None:
                    if decision.advantage is None:
                        raise ValueError("LoopCache margin needs the current child's logit")
                    if decision.advantage < self.margin:
                        continue
                if lane.readout == "target":
                    self.target_replacements += 1
                else:
                    self.dynamic_replacements += 1
            self.frontier[i + 1:] = [self._birth(decision.token, row)]
            break
        verified = ()
        if self.frontier[0].completed == self.depth:
            root = self.frontier.pop(0)
            verified = (root.key,)
            self._append(readouts[root.key].token)
            if self.stop is not None:
                self.frontier.clear()
        return Retention(verified, tuple(sorted(old.difference(verified, (r.key for r in self.frontier)))))
