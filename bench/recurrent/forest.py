"""Global execution or confidence-based residency budgets for LoopFill forests.

Confidence is the current draft/suffix path score, not a calibrated probability
of target acceptance. Exact target verification remains mandatory.
"""
from dataclasses import asdict, dataclass, replace
from math import isfinite
from time import perf_counter

from .policies import LoopFill
from .runtime import Retention


@dataclass(frozen=True)
class ForestConfig:
    cells_per_request: int = 2
    allocation: str = "global"
    priority: str = "probability"
    layout: str = "split"
    prune_nodes: int | None = None
    min_confidence: float = 0.0

    def __post_init__(self):
        if type(self.cells_per_request) is not int or self.cells_per_request < 1:
            raise ValueError("Forest must reserve at least one exact cell per request")
        if self.allocation not in ("global", "independent"):
            raise ValueError("Unknown Forest allocation")
        if self.priority not in ("probability", "remaining"):
            raise ValueError("Unknown Forest priority")
        if self.layout not in ("split", "tree"):
            raise ValueError("Unknown Forest physical layout")
        if (type(self.min_confidence) not in (int, float) or not isfinite(self.min_confidence)
                or not 0 <= self.min_confidence <= 1
                or (self.prune_nodes is None and self.min_confidence)):
            raise ValueError("Confidence thresholds require a bounded pruning policy")
        if self.prune_nodes is not None and (
            type(self.prune_nodes) is not int or self.prune_nodes < 0
            or self.cells_per_request != self.prune_nodes + 1 or self.priority != "probability"
        ):
            raise ValueError("Confidence pruning advances all survivors within its root-plus-node budget")


class ForestTree(LoopFill):
    """LoopFill candidates with accounting that includes rejected and tail work."""

    def __init__(self, *args, defer_pruning=False, **kwargs):
        self.defer_pruning = defer_pruning
        super().__init__(*args, **kwargs)
        self.executed_cells = self.committed_cells = self.discarded_cells = 0

    def _prune(self):
        if not self.defer_pruning:
            super()._prune()

    def keep(self, keys):
        removed = self.nodes.keys() - keys
        # These are actually executed cells, including work on now-evicted
        # candidates. Virtual, never-executed proposals have zero work.
        self.discarded_cells += sum(self.nodes[key].completed for key in removed)
        self._retain(keys)
        return removed

    def step(self, lanes, readouts):
        before = dict(self.nodes)  # Keep references across commit and local pruning.
        delta = super().step(lanes, readouts)
        self.executed_cells += len(lanes)
        self.committed_cells += sum(before[key].completed for key in delta.verified)
        self.discarded_cells += sum(before[key].completed for key in delta.discarded)
        return delta

    def work(self):
        return dict(executed=self.executed_cells, committed=self.committed_cells,
                    discarded=self.discarded_cells,
                    outstanding=sum(node.completed for node in self.nodes.values()))


class ForestController:
    """B2/B3 controls: exact roots first, then dependency-ready speculative cells.

    `remaining` ranks by path-score / remaining loop passes. This is explicitly
    a heuristic for future work, not a claim that sunk computation is a reward
    or that shallow softmax scores are calibrated target-acceptance probabilities.
    """

    def __init__(self, depth, draft_depths, *, config=None, loopfill=None):
        self.depth, self.draft_depths = depth, tuple(draft_depths)
        self.config = config or ForestConfig()
        self.loopfill = dict(loopfill or {})
        self.trees = {}
        self.steps = self.selected_cells = self.eligible_cells = 0
        self.paused_node_steps = self.resumed_nodes = 0
        self.planning_seconds = 0.0
        self._paused = set()
        self.pruning_seconds = 0.0
        self.proposed_node_steps = self.kept_node_steps = self.pruned_nodes = 0
        self.pruned_computed_nodes = 0
        self.pruning_trace = []
        self.max_request_candidates = 0

    def make_policy(self, request):
        policy = ForestTree(request, self.depth, self.draft_depths,
                            defer_pruning=self.config.prune_nodes is not None, **self.loopfill)
        self.trees[request.request_id] = policy
        return policy

    def prepare(self, policies):
        """Globally prune after draft feedback, before allocating the next KV rows."""
        if self.config.prune_nodes is None:
            return Retention()
        if not policies:
            raise ValueError("Confidence pruning requires active policies")
        begin = perf_counter()
        candidates = []
        keep = {p.root for p in policies}
        counts = [0] * len(policies)
        for index, p in enumerate(policies):
            if p.root is None or p.stop is not None:
                raise ValueError("Confidence pruning needs a live exact root for every request")
            tie = (index - self.steps) % len(policies)
            for node, path, score in p._walk():
                if node.key != p.root:
                    candidates.append((-score, len(path), path, tie, index, node.key, node.parent))
        self.proposed_node_steps += len(candidates)
        budget = self.config.prune_nodes * len(policies)
        chosen = 0
        cutoff = None
        for negative, _, _, _, index, key, parent in sorted(candidates):
            if chosen >= budget:
                break
            score = -negative
            if score < self.config.min_confidence:
                break
            if self.config.allocation == "independent" and counts[index] >= self.config.prune_nodes:
                continue
            # Path scores cannot exceed their ancestors' scores. The explicit
            # closure check also protects equal-score and threshold boundaries.
            if parent not in keep:
                continue
            keep.add(key)
            counts[index] += 1
            chosen += 1
            cutoff = score
        removed = set()
        for p in policies:
            self.pruned_computed_nodes += sum(n.completed > 0 for k, n in p.nodes.items() if k not in keep)
            removed.update(p.keep(keep))
        self.kept_node_steps += chosen
        self.pruned_nodes += len(removed)
        self.max_request_candidates = max(self.max_request_candidates, *counts)
        if self.steps % 16 == 0:
            self.pruning_trace.append(dict(step=self.steps, budget=budget, kept=chosen, cutoff=cutoff,
                                          per_request={p.request.request_id: n for p, n in zip(policies, counts)}))
        self.pruning_seconds += perf_counter() - begin
        return Retention(discarded=tuple(sorted(removed)))

    def plan(self, policies):
        begin = perf_counter()
        if not policies or any(not isinstance(p, ForestTree) or p.stop is not None for p in policies):
            raise ValueError("Forest requires active ForestTree policies")
        frontiers = [p.plan() for p in policies]
        if self.config.prune_nodes is not None:
            if any(p.root not in {lane.key for lane in group} for p, group in zip(policies, frontiers)):
                raise ValueError("Confidence pruning lost an exact root")
            groups = tuple(frontiers)
            if self.config.layout == "tree":
                groups = tuple(tuple(replace(lane, tree_pack=True) for lane in group) for group in groups)
            self.selected_cells += sum(map(len, groups))
            self.eligible_cells += sum(map(len, groups))
            self.steps += 1
            self.planning_seconds += perf_counter() - begin
            return groups
        chosen, counts, candidates = set(), [0] * len(policies), []
        for index, (p, lanes) in enumerate(zip(policies, frontiers, strict=True)):
            by_key = {lane.key: lane for lane in lanes}
            if p.root not in by_key:
                raise ValueError("Every Forest request must have a runnable exact root")
            chosen.add(p.root)
            counts[index] = 1
            # Rotate tie-breaking across requests; identical replicas should not
            # always grant spare work to the same request ID.
            tie = (index - self.steps) % len(policies)
            for node, path, score in p._walk():
                if node.key == p.root or node.key not in by_key:
                    continue
                if self.config.priority == "remaining":
                    score /= p.depth - node.completed
                candidates.append((-score, len(path), tie, node.key, index, by_key[node.key]))
        limit = len(policies) * self.config.cells_per_request
        # Scores are nonincreasing along a path (including remaining-work
        # priority), so any required ancestor is considered before its child.
        for _, _, _, key, index, lane in sorted(candidates):
            if len(chosen) >= limit:
                break
            if self.config.allocation == "independent" and counts[index] >= self.config.cells_per_request:
                continue
            p = policies[index]
            parent = p.nodes.get(lane.parent)
            if parent is not None and parent.completed <= lane.loop and not (
                parent.completed == lane.loop and parent.key in chosen
            ):
                continue
            chosen.add(key)
            counts[index] += 1
        groups = tuple(tuple(lane for lane in lanes if lane.key in chosen) for lanes in frontiers)
        if self.config.layout == "tree":
            groups = tuple(tuple(replace(lane, tree_pack=True) for lane in group) for group in groups)
        live = {lane.key for lanes in frontiers for lane in lanes}
        self.resumed_nodes += len(chosen & self._paused)
        self._paused = live - chosen
        self.paused_node_steps += len(self._paused)
        self.eligible_cells += len(live)
        self.selected_cells += len(chosen)
        self.steps += 1
        self.planning_seconds += perf_counter() - begin
        return groups

    def observe(self, policies, groups, elapsed):
        # No timing-based tuning on the evaluation inputs in this first control.
        pass

    def diagnostics(self):
        work = {key: tree.work() for key, tree in self.trees.items()}
        for row in work.values():
            if row["executed"] != row["committed"] + row["discarded"] + row["outstanding"]:
                raise RuntimeError("Forest cell accounting did not conserve executed work")
        return dict(config=asdict(self.config), candidate_options=self.loopfill,
                    scope=("batch_confidence_pruning" if self.config.prune_nodes is not None
                           else "global_execution_budget_local_residency"),
                    steps=self.steps, selected_cells=self.selected_cells, eligible_cells=self.eligible_cells,
                    paused_node_steps=self.paused_node_steps, resumed_nodes=self.resumed_nodes,
                    planning_seconds=self.planning_seconds, work=work,
                    pruning=dict(seconds=self.pruning_seconds, proposed_node_steps=self.proposed_node_steps,
                                 kept_node_steps=self.kept_node_steps, discarded_nodes=self.pruned_nodes,
                                 discarded_computed_nodes=self.pruned_computed_nodes,
                                 max_request_candidates=self.max_request_candidates, trace=self.pruning_trace))
