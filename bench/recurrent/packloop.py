"""Greedy PackLoop chain and screening, with a fixed-cadence diagnostic."""
from dataclasses import dataclass
from itertools import groupby

from .copyloop import lookup_continuation
from .runtime import Lane, NodeKey, Retention


@dataclass(slots=True)
class _Cell:
    key: NodeKey
    parent: NodeKey | None
    position: int
    token: int
    completed: int = 0


class PackLoopFixed:
    """Use one linear speculative path; a deeper readout can replace its tail."""

    def __init__(self, request, depth, draft_depth, *, width=8, block=8, cadence=3, packed=True,
                 copy_proposals=True, screen_all=True):
        if not 1 <= draft_depth < depth or not 1 <= cadence <= block or width < 1:
            raise ValueError("Invalid PackLoop draft depth, width or cadence")
        self.request, self.depth, self.draft_depth = request, depth, draft_depth
        self.draft_depths = tuple(range(draft_depth, depth)) if screen_all else (draft_depth,)
        self.width, self.block, self.cadence, self.packed = width, block, cadence, packed
        self.copy_proposals = copy_proposals
        self.output = []
        self.stop = None
        self.frontier = []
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

    def _copy_into_row(self):
        if not self.copy_proposals or not self.frontier or self.frontier[-1].completed:
            return
        available = 0
        for cell in reversed(self.frontier):
            if cell.completed:
                break
            available += 1
        limit = min(self.width - available, self.last_input - self.frontier[-1].position)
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
            self._copy_into_row()

    def plan(self):
        lanes, held = [], []
        for loop, group in groupby(self.frontier, lambda cell: cell.completed):
            cap = self.width if loop < self.draft_depth or self.cadence == 1 else self.block
            end = loop + 1
            role = "target" if end == self.depth else "draft" if end in self.draft_depths else None
            row = [Lane(cell.key, cell.parent, cell.position, cell.token, loop, role, topk=0, pack=self.packed)
                   for cell in list(group)[:cap]]
            if loop == self.draft_depth and len(row) < self.cadence:
                held = row
            else:
                lanes.extend(row)
        # At the tail, no new shallow work can fill the first deep row.
        return tuple(lanes or held)

    def step(self, lanes, readouts):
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
                del self.frontier[i + 1:]
                self._birth(token, cell)
                break  # A rejected descendant's readout cannot affect the new path.
        if verified:
            del self.frontier[:len(verified)]
        self._copy_into_row()
        discarded = old.difference(verified, (cell.key for cell in self.frontier))
        return Retention(tuple(verified), tuple(sorted(discarded)))
