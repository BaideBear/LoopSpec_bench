"""Fixed-depth, greedy WaveFront with per-request cascade rollback."""
from dataclasses import dataclass

from .runtime import Lane, NodeKey, Request, Retention


@dataclass(slots=True)
class _Wave:
    key: NodeKey
    parent: NodeKey | None
    position: int
    token: int
    completed: int = 0


class WaveFront:
    # The pinned Huginn scheduler rewrites one coda timeline at both endpoints.
    share_readout_cache = True

    def __init__(self, request: Request, depth: int, draft_depth: int):
        if not 1 <= draft_depth < depth:
            raise ValueError("WaveFront draft depth must be inside the recurrent stack")
        self.request, self.depth, self.draft_depths = request, depth, (draft_depth,)
        self.output: list[int] = []
        self.stop: str | None = None
        self.frontier: list[_Wave] = []
        self._next_id = 0
        self.acceptances = self.rejections = 0

    def _append(self, token):
        self.output.append(token)
        if token in self.request.eos_ids:
            self.stop = "eos"
        elif len(self.output) == self.request.max_new_tokens:
            self.stop = "length"

    def _birth(self, token, source=None):
        key = self.request.request_id, self._next_id
        self._next_id += 1
        return _Wave(key, None if source is None else source.key,
                     len(self.request.prompt) if source is None else source.position + 1, token)

    def start(self, first_token):
        if self.output or not self.request.max_new_tokens:
            raise ValueError("WaveFront requires a fresh request with output budget")
        self._append(first_token)
        if self.stop is None:
            self.frontier.append(self._birth(first_token))

    def plan(self):
        def role(row):
            end = row.completed + 1
            return "target" if end == self.depth else "draft" if end in self.draft_depths else None

        return tuple(Lane(row.key, row.parent, row.position, row.token, row.completed, role(row), topk=0)
                     for row in self.frontier)

    def step(self, lanes, readouts):
        old = {row.key for row in self.frontier}
        draft = target = None
        for row, lane in zip(self.frontier, lanes, strict=True):
            row.completed += 1
            if lane.readout == "target":
                if target is not None or row is not self.frontier[0]:
                    raise RuntimeError("fixed-depth WaveFront produced targets out of order")
                target = row
            elif lane.readout == "draft":
                if draft is not None:
                    raise RuntimeError("fixed-depth WaveFront produced multiple draft endpoints")
                draft = row
        verified = ()
        rejected = False
        if target is not None:
            self.frontier.pop(0)
            verified = (target.key,)
            token = readouts[target.key].token
            successor = self.frontier[0] if self.frontier else None
            if successor is not None:
                rejected = successor.token != token
                self.rejections += rejected
                self.acceptances += not rejected
            self._append(token)
            if self.stop is not None:
                self.frontier.clear()
            elif successor is None or rejected:
                self.frontier = [self._birth(token, target)]
        # Drafts are created only after verification, so a rollback can cancel
        # the shallow readout from this same tick before it spawns a new row.
        if self.stop is None and not rejected and draft is not None:
            self.frontier.append(self._birth(readouts[draft.key].token, draft))
        return Retention(verified, tuple(sorted(old.difference(verified, (r.key for r in self.frontier)))))

    def quiet_horizon(self, lanes, limit):
        from .quiet import quiet_horizon

        return quiet_horizon(lanes, (*self.draft_depths, self.depth), limit)

    def step_quiet(self, lanes, iterations):
        from .quiet import validate_quiet

        validate_quiet(lanes, (*self.draft_depths, self.depth), iterations)
        for node, lane in zip(self.frontier, lanes, strict=True):
            if node.key != lane.key or node.completed != lane.loop:
                raise ValueError("Quiet advancement changed the WaveFront frontier")
            node.completed += iterations
        return Retention()
