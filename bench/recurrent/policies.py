"""Greedy reference policies for the shared, resumable recurrent executor."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from .runtime import Lane, NodeKey, Readout, Request, Retention
from .suffix import LocalSuffixIndex, best_suffix_tree


@dataclass
class _Node:
    key: NodeKey
    parent: NodeKey | None
    position: int
    token: int
    completed: int = 0
    target: int | None = None
    weight: float = 1.0
    shallow_seen: bool = False
    children: dict[int, NodeKey] = field(default_factory=dict)
    origin: tuple[str, int | None, int | None] | None = None


@dataclass(frozen=True, slots=True)
class LoopFillEmission:
    output_index: int
    step: int
    token: int
    matched_node: int | None
    source: str
    shallow_depth: int | None
    shallow_rank: int | None
    completed_loops: int
    target_depth: int
    has_next_input: bool
    candidate_status: str
    first_proposed_step: int | None
    matched_proposed_step: int | None
    capacity_prunes: int


class GreedyPipeline:
    """AR with no draft depths; WFD/greedy LoopSpec primitives with 1/2 depths."""

    topk = 0

    def __init__(self, request: Request, depth: int, draft_depths: tuple[int, ...] = ()):
        if depth < 1 or tuple(sorted(set(draft_depths))) != draft_depths or any(
            d <= 0 or d >= depth for d in draft_depths
        ):
            raise ValueError("invalid recurrent depths")
        self.request, self.depth, self.draft_depths = request, depth, draft_depths
        self.output: list[int] = []
        self.stop: str | None = None
        self.nodes: dict[NodeKey, _Node] = {}
        self.root: NodeKey | None = None
        self._next_node = 0
        self._commit_hook = None

    @property
    def supports_position_sampling(self):
        return not self.draft_depths

    def start(self, first_token: int) -> None:
        if self.output or self.request.max_new_tokens < 1:
            raise RuntimeError("policy start requires a fresh request with output budget")
        self._append(first_token)
        if self.stop is None:
            self.root = self._new(first_token, None).key
            self._on_root()

    def _append(self, token: int):
        self.output.append(token)
        if token in self.request.eos_ids:
            self.stop = "eos"
        elif len(self.output) >= self.request.max_new_tokens:
            self.stop = "length"

    def _new(self, token: int, parent: _Node | None, weight: float = 1.0, *, origin=None) -> _Node:
        if parent is not None and token in parent.children:
            return self.nodes[parent.children[token]]
        key = self.request.request_id, self._next_node
        self._next_node += 1
        node = _Node(key, None if parent is None else parent.key,
                     len(self.request.prompt) if parent is None else parent.position + 1, token,
                     weight=weight, origin=origin)
        self.nodes[key] = node
        if parent is not None:
            parent.children[token] = key
        return node

    def _candidate_allowed(self, node):
        # A node is a model input, not the output it will predict.
        return node.position + 1 < len(self.request.prompt) + self.request.max_new_tokens - 1

    def _on_root(self):
        pass

    def _shallow(self, node, readout):
        if self._candidate_allowed(node):
            self._new(readout.token, node)

    def _walk(self):
        if self.root is None:
            return
        pending = [(self.root, (), 1.0)]
        while pending:
            key, path, score = pending.pop()
            node = self.nodes[key]
            yield node, path, score
            for token, child in reversed(tuple(node.children.items())):
                pending.append((child, path + (token,), score * self.nodes[child].weight))

    def _retain(self, keep):
        self.nodes = {key: node for key, node in self.nodes.items() if key in keep}
        for node in self.nodes.values():
            node.children = {tok: key for tok, key in node.children.items() if key in keep}

    def plan(self) -> tuple[Lane, ...]:
        if self.stop is not None:
            return ()
        lanes = []
        for node, _, _ in sorted(self._walk(), key=lambda entry: (entry[0].position, entry[0].key)):
            if node.completed >= self.depth:
                continue
            end = node.completed + 1
            readout = "target" if end == self.depth else "draft" if end in self.draft_depths else None
            sampling = self.request.sampling
            draw = (sampling.draw(node.position + 1 - len(self.request.prompt))
                    if sampling is not None and readout == "target" else None)
            lanes.append(Lane(node.key, node.parent, node.position, node.token, node.completed,
                              readout, self.topk if readout == "draft" else 1, sample=draw))
        return tuple(lanes)

    def quiet_horizon(self, lanes, limit):
        from .quiet import quiet_horizon

        return quiet_horizon(lanes, (*self.draft_depths, self.depth), limit)

    def step_quiet(self, lanes, iterations):
        from .quiet import validate_quiet

        validate_quiet(lanes, (*self.draft_depths, self.depth), iterations)
        for lane in lanes:
            node = self.nodes[lane.key]
            if node.completed != lane.loop:
                raise ValueError("Quiet advancement starts at the wrong node depth")
            node.completed += iterations
        return Retention()

    def step(self, lanes, readouts) -> Retention:
        known = set(self.nodes)
        for lane in lanes:
            self.nodes[lane.key].completed += 1
            if lane.readout == "target":
                self.nodes[lane.key].target = readouts[lane.key].token
        for lane in lanes:
            if lane.readout == "draft" and lane.key in self.nodes:
                self._shallow(self.nodes[lane.key], readouts[lane.key])
        verified = []
        while self.root is not None and self.nodes[self.root].target is not None:
            root = self.nodes[self.root]
            token = root.target
            verified.append(root.key)
            if self._commit_hook is not None:
                self._commit_hook(root, token)
            self._append(token)
            if self.stop is not None:
                self.root = None
                self._retain(set())
                break
            child = root.children.get(token)
            self.root = child if child is not None else self._new(token, root).key
            self._retain({node.key for node, _, _ in self._walk()})
            self._on_root()
        discarded = known.difference(self.nodes, verified)
        return Retention(tuple(verified), tuple(sorted(discarded)))


class LoopFill(GreedyPipeline):
    supports_position_sampling = True

    def __init__(
        self, request: Request, depth: int, draft_depths: tuple[int, ...],
        *, topk: int = 2, nodes: int = 16, suffix_budget: int = 4, scale: float = 0.7,
        history=(), requery: bool = True, indexed: bool = False, audit_emissions=False,
    ):
        super().__init__(request, depth, draft_depths)
        if topk < 1 or nodes < 0 or suffix_budget < 0 or not math.isfinite(scale) or scale < 0:
            raise ValueError("invalid LoopFill candidate bounds")
        self.topk, self.budget, self.suffix_budget, self.scale = topk, nodes, suffix_budget, scale
        self.history, self.requery = history, requery
        self.local_index = LocalSuffixIndex(request.prompt) if indexed else None
        self.emissions: list[LoopFillEmission] | None = [] if audit_emissions else None
        self._audit_step = 0
        if audit_emissions:
            self._commit_hook = self._record_emission
            self._proposed_at: dict[NodeKey, int] = {}
            self._first_proposal: dict[tuple[NodeKey, int], int] = {}
            self._capacity_prunes: dict[tuple[NodeKey, int], int] = {}

    def step(self, lanes, readouts):
        if self.emissions is not None:
            self._audit_step += 1
        return super().step(lanes, readouts)

    def step_quiet(self, lanes, iterations):
        delta = super().step_quiet(lanes, iterations)
        if self.emissions is not None:
            self._audit_step += iterations
        return delta

    def _record_emission(self, root, token):
        match = self.nodes.get(root.children.get(token))
        origin = match.origin if match is not None else None
        source, depth, rank = origin if origin is not None else ("none", None, None)
        edge = root.key, token
        prunes = self._capacity_prunes.get(edge, 0)
        has_next = len(self.output) + 1 < self.request.max_new_tokens and token not in self.request.eos_ids
        if not has_next:
            status = "no_next_input"
        elif match is not None:
            status = "matched_computed" if match.completed else "matched_uncomputed"
        else:
            status = "capacity_pruned" if prunes else "not_proposed"
        self.emissions.append(LoopFillEmission(
            len(self.output), self._audit_step, token, match.key[1] if match is not None else None,
            source, depth, rank, match.completed if match is not None else 0, self.depth,
            has_next, status, self._first_proposal.get(edge),
            self._proposed_at.get(match.key) if match is not None else None, prunes,
        ))

    def _record_proposal(self, node):
        self._proposed_at.setdefault(node.key, self._audit_step)
        self._first_proposal.setdefault((node.parent, node.token), self._audit_step)

    def _append(self, token: int):
        super()._append(token)
        if self.local_index is not None:
            self.local_index.append(token)

    def _prune(self):
        entries = list(self._walk())
        if len(entries) <= self.budget + 1:
            return
        entries.sort(key=lambda item: (-item[2], len(item[1]), item[1]))
        if self.emissions is not None:
            for node, _, _ in entries[self.budget + 1:]:
                edge = node.parent, node.token
                self._capacity_prunes[edge] = self._capacity_prunes.get(edge, 0) + 1
        self._retain({node.key for node, _, _ in entries[:self.budget + 1]})

    def _retrieve(self, node):
        if not self.budget or not self.suffix_budget or not self._candidate_allowed(node):
            return
        path = next(path for n, path, _ in self._walk() if n.key == node.key)
        local = self.request.prompt + tuple(self.output)
        tree = best_suffix_tree(local + path, self.local_index or local, self.history, self.suffix_budget)
        added = {(): node}
        origin = ("suffix", None, None) if self.emissions is not None else None
        for edge in tree:
            parent = added.get(edge.path[:-1])
            if parent is not None and self._candidate_allowed(parent):
                child = self._new(edge.path[-1], parent, min(1.0, self.scale * edge.probability), origin=origin)
                added[edge.path] = child
                if origin is not None:
                    self._record_proposal(child)

    def _on_root(self):
        self._retrieve(self.nodes[self.root])
        self._prune()

    def _shallow(self, node, readout: Readout):
        if not self.budget or not self._candidate_allowed(node):
            return
        if not 0 < len(readout.top) <= self.topk or len(dict(readout.top)) != len(readout.top) or any(
            not 0 <= prob <= 1 for _, prob in readout.top
        ):
            raise ValueError("LoopFill needs distinct full-vocabulary top-k probabilities")
        top = dict(readout.top)
        for token, key in node.children.items():
            self.nodes[key].weight = top.get(token, 0.0)
        new_shallow = []
        for rank, (token, probability) in enumerate(readout.top, 1):
            origin = ("shallow", node.completed, rank) if self.emissions is not None else None
            child = self._new(token, node, probability, origin=origin)
            if origin is not None:
                self._record_proposal(child)
            if not child.shallow_seen:
                child.shallow_seen = True
                new_shallow.append(child.key)
        self._prune()
        if self.requery:
            for key in new_shallow:
                if key in self.nodes:
                    self._retrieve(self.nodes[key])
            self._prune()
