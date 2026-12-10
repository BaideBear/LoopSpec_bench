"""Resumable greedy LoopSpec cycles, preserving upstream proposal order."""
from dataclasses import dataclass

from .runtime import Lane, NodeKey, Request, Retention


@dataclass(slots=True)
class _Replica:
    key: NodeKey
    parent: NodeKey | None
    index: int
    token: int
    origin_depth: int | None
    completed: int = 0
    q1: int | None = None
    q2: int | None = None


class LoopSpec:
    supports_atomic_core_reuse = True

    def __init__(self, request: Request, depth: int, stride: int, second_step: int | None = None):
        if not 1 <= stride < depth or depth % stride:
            raise ValueError("LoopSpec stride must be a positive divisor smaller than depth")
        if second_step is not None and not 1 < second_step < depth // stride:
            raise ValueError("LoopSpec q2 must be between q1 and the target")
        self.request, self.depth, self.stride = request, depth, stride
        self.q2_depth = None if second_step is None else stride * second_step
        self.draft_depths = (stride,) if self.q2_depth is None else (stride, self.q2_depth)
        self.output: list[int] = []
        self.stop: str | None = None
        self.frontier: list[_Replica] = []
        self._next_id = 0

    @property
    def max_rows(self) -> int:
        """Bound live lanes by the full tree over one verification window."""
        cycles = self.depth // self.stride
        if self.q2_depth is None:
            return cycles
        second = self.q2_depth // self.stride
        births = [1] * second
        for i in range(second, cycles):
            births.append(births[i - 1] + births[i - second])
        return sum(births)

    def _append(self, token):
        self.output.append(token)
        if token in self.request.eos_ids:
            self.stop = "eos"
        elif len(self.output) == self.request.max_new_tokens:
            self.stop = "length"

    def _birth(self, token, parent=None, origin_depth=None):
        key = self.request.request_id, self._next_id
        self._next_id += 1
        return _Replica(key, None if parent is None else parent.key,
                        1 if parent is None else parent.index + 1, token, origin_depth)

    def start(self, first_token: int):
        if self.output or not self.request.max_new_tokens:
            raise ValueError("LoopSpec requires a fresh request with output budget")
        self._append(first_token)
        if self.stop is None:
            self.frontier.append(self._birth(first_token))

    def plan(self):
        lanes = []
        for row in self.frontier:
            end = row.completed + self.stride
            role = ("target" if end == self.depth else
                    "draft" if end in self.draft_depths else None)
            lanes.append(Lane(row.key, row.parent, len(self.request.prompt) + row.index - 1,
                              row.token, row.completed, role, topk=0, iterations=self.stride))
        return tuple(lanes)

    def step(self, lanes, readouts):
        following, births = [], []
        final = None
        old = {row.key for row in self.frontier}
        for row, lane in zip(self.frontier, lanes, strict=True):
            row.completed += self.stride
            if lane.readout == "target":
                if final is not None:
                    raise RuntimeError("multiple LoopSpec branches reached target depth")
                final = row
                continue
            following.append(row)
            if lane.readout != "draft":
                continue
            token = readouts[row.key].token
            if row.completed == self.stride:
                row.q1 = token
            elif token != row.q1:
                row.q2 = token
            else:
                continue
            if row.index + 1 < self.request.max_new_tokens:
                births.append(self._birth(token, row, row.completed))
        following.extend(births)

        if final is None:
            self.frontier = following
            return Retention()

        if final.index != len(self.output):
            raise RuntimeError("LoopSpec attempted to commit out of order")
        token = readouts[final.key].token
        self._append(token)
        if self.stop is not None:
            following = []
        else:
            accepted_depth = self.stride if token == final.q1 else self.q2_depth if token == final.q2 else None
            selected = next((row for row in following if row.parent == final.key and
                             row.token == token and row.origin_depth == accepted_depth), None)
            if selected is None:
                selected = self._birth(token, final, self.depth)
                following.append(selected)
            # Parents may precede children in logical ancestry without preceding
            # them in the caller's physical batch. Traverse the frontier graph.
            children = {}
            for row in following:
                children.setdefault(row.parent, []).append(row.key)
            live, todo = set(), [selected.key]
            while todo:
                key = todo.pop()
                live.add(key)
                todo.extend(children.get(key, ()))
            following = [row for row in following if row.key in live]
        self.frontier = following
        pruned = old.difference((final.key,), (row.key for row in following))
        return Retention((final.key,), tuple(sorted(pruned)))
