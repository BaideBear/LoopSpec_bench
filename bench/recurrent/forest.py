"""Experimental global *execution* budget over bounded LoopFill trees.

This first control retains LoopFill's candidate source and local residency cap.
It does not implement a global residency budget, calibrated survival estimates,
or calibrated row costs. Optional native packing preserves exact KV lineage.
"""
from dataclasses import asdict, dataclass, replace
from time import perf_counter

from .policies import LoopFill


@dataclass(frozen=True)
class ForestConfig:
    cells_per_request: int = 2
    allocation: str = "global"
    priority: str = "probability"
    layout: str = "split"

    def __post_init__(self):
        if type(self.cells_per_request) is not int or self.cells_per_request < 1:
            raise ValueError("Forest must reserve at least one exact cell per request")
        if self.allocation not in ("global", "independent"):
            raise ValueError("Unknown Forest allocation")
        if self.priority not in ("probability", "remaining"):
            raise ValueError("Unknown Forest priority")
        if self.layout not in ("split", "tree"):
            raise ValueError("Unknown Forest physical layout")


class ForestTree(LoopFill):
    """LoopFill candidates with accounting that includes rejected and tail work."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.executed_cells = self.committed_cells = self.discarded_cells = 0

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

    def make_policy(self, request):
        policy = ForestTree(request, self.depth, self.draft_depths, **self.loopfill)
        self.trees[request.request_id] = policy
        return policy

    def plan(self, policies):
        begin = perf_counter()
        if not policies or any(not isinstance(p, ForestTree) or p.stop is not None for p in policies):
            raise ValueError("Forest requires active ForestTree policies")
        frontiers = [p.plan() for p in policies]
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
                    scope="global_execution_budget_local_residency",
                    steps=self.steps, selected_cells=self.selected_cells, eligible_cells=self.eligible_cells,
                    paused_node_steps=self.paused_node_steps, resumed_nodes=self.resumed_nodes,
                    planning_seconds=self.planning_seconds, work=work)
