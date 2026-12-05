"""Research control: retain the candidate forest, budget only its execution.

This is a falsifiable stage-aware scheduling control, not a calibrated
commitment-value model. Selection is held until a selected readout event.
"""
from dataclasses import asdict, dataclass
from collections import defaultdict
from time import perf_counter

from .forest import ForestController
from .forest_opportunity import dependency_bundle, key, matched_choices, snapshot


def protected_choices(rows, runnable, rows_per_request=3):
    """Keep the visible best continuation; spend only spare soft budget on branches.

    Uses current scores and legal physical stages. No future target labels.
    The row budget is soft when the protected path already exceeds it.
    """
    runnable = {key(k) for k in runnable}
    states = {key(r["key"]): r for r in rows}
    children = defaultdict(list)
    for row in rows:
        children[key(row["parent"])].append(key(row["key"]))
    roots = {k for k in runnable if states[k]["root"]}
    if len(roots) != len({k[0] for k in runnable}):
        raise ValueError("Every request needs its runnable exact root")
    protected = set()
    for root in roots:
        current, visited = root, set()
        while current is not None:
            if current in visited:
                raise ValueError("Cyclic predicted continuation")
            visited.add(current)
            if current in runnable:
                bundle = dependency_bundle(current, states, runnable)
                if bundle is not None:
                    protected.update(bundle)
            options = children.get(current, ())
            current = min(options, key=lambda k: (-states[k]["score"], k)) if options else None
    budget = max(rows_per_request * len(roots), len(protected))
    chosen = set(protected)
    for candidate in sorted(runnable - chosen,
                            key=lambda k: (-states[k]["score"], states[k]["position"], k)):
        bundle = dependency_bundle(candidate, states, runnable)
        if bundle is not None and len(chosen | bundle) <= budget:
            chosen.update(bundle)
    return chosen, protected


@dataclass(frozen=True)
class StageBudget:
    rows_per_request: int = 3
    allocation: str = "global"
    priority: str = "probability"
    min_active: int = 16

    def __post_init__(self):
        if type(self.rows_per_request) is not int or self.rows_per_request < 1:
            raise ValueError("Positive execution rows per request required")
        if self.allocation not in ("global", "independent"):
            raise ValueError("Unknown execution allocation")
        if self.priority not in ("probability", "remaining", "protected"):
            raise ValueError("Unknown execution priority")
        if type(self.min_active) is not int or self.min_active < 1:
            raise ValueError("Positive active threshold required")


class StageBudgetController(ForestController):
    def __init__(self, *args, stage_budget, **kwargs):
        super().__init__(*args, **kwargs)
        self.stage_budget = StageBudget(**stage_budget)
        cfg = self.config
        if (cfg.prune_nodes is None or cfg.allocation != "independent" or not cfg.fast_prepare
                or cfg.budget_scope != "active" or cfg.residency_priority != "probability"
                or cfg.min_confidence or cfg.borrow_policy != "all"
                or cfg.pause_zero_min_active is not None or cfg.readout_bands):
            raise ValueError("Execution-budget qualification needs the fixed independent residency policy")
        self._epoch_keys = None
        self._epoch_roots = None
        self._execution_paused = set()
        self._frontier_count = 0
        self._budget_enabled = False
        self.stage_planning_seconds = 0.
        self.stage_counts = dict(decisions=0, reuse_steps=0, enabled_steps=0,
                                 paused_row_steps=0, resumed_nodes=0, resumed_invested_rows=0,
                                 dependency_quiet_caps=0, protected_rows_at_decisions=0,
                                 soft_budget_excess_rows_at_decisions=0)

    def plan(self, policies):
        # Preserve policy planning and residency once. Only filter its lanes.
        groups = super().plan(policies)
        started = perf_counter()
        cfg = self.stage_budget
        self._budget_enabled = len(policies) >= cfg.min_active
        if not self._budget_enabled:
            self._epoch_keys = self._epoch_roots = None
            self._execution_paused = set()
            self.stage_planning_seconds += perf_counter() - started
            return groups
        lanes = {lane.key: lane for group in groups for lane in group}
        roots = tuple(p.root for p in policies)
        states = {node.key: node for p in policies for node in p.nodes.values()}
        epoch_ready = self._epoch_keys is not None and self._epoch_keys <= lanes.keys()
        if epoch_ready:
            for current in self._epoch_keys:
                parent = states[current].parent
                if parent in states:
                    diff = states[parent].completed - states[current].completed
                    if diff < 0 or diff == 0 and parent not in self._epoch_keys:
                        epoch_ready = False
                        break
        if (self._epoch_keys is None or roots != self._epoch_roots
                or not epoch_ready):
            rows = snapshot(policies)
            protected = set()

            def select(current_rows, current_lanes):
                if cfg.priority == "protected":
                    selected, path = protected_choices(current_rows, current_lanes, cfg.rows_per_request)
                    protected.update(path)
                    return selected
                return matched_choices(current_rows, current_lanes, cfg.rows_per_request - 1,
                                       remaining=cfg.priority == "remaining")

            if cfg.allocation == "global":
                chosen = select(rows, lanes)
            else:
                chosen = set()
                for p, group in zip(policies, groups, strict=True):
                    local = [r for r in rows if r["key"][0] == p.request.request_id]
                    chosen.update(select(local, [lane.key for lane in group]))
            self.stage_counts["protected_rows_at_decisions"] += len(protected)
            self.stage_counts["soft_budget_excess_rows_at_decisions"] += max(
                0, len(chosen) - cfg.rows_per_request * len(policies))
            self._epoch_keys, self._epoch_roots = chosen, roots
            self.stage_counts["decisions"] += 1
        else:
            chosen = self._epoch_keys
            self.stage_counts["reuse_steps"] += 1
        if not set(roots) <= chosen:
            raise RuntimeError("Execution selection lost required root progress")
        # The closure is revalidated against the current physical frontier,
        # including when an earlier selection is held within its epoch.
        for current in chosen:
            parent = states[current].parent
            if parent in states:
                diff = states[parent].completed - states[current].completed
                if diff < 0 or diff == 0 and parent not in chosen:
                    raise RuntimeError("Execution epoch crossed an unselected dependency")
        selected = tuple(tuple(lane for lane in group if lane.key in chosen) for group in groups)
        paused, resumed = lanes.keys() - chosen, chosen & self._execution_paused
        self.stage_counts["enabled_steps"] += 1
        self.stage_counts["paused_row_steps"] += len(paused)
        self.stage_counts["resumed_nodes"] += len(resumed)
        self.stage_counts["resumed_invested_rows"] += sum(states[k].completed for k in resumed)
        self.paused_node_steps += len(paused)
        self.resumed_nodes += len(resumed)
        self.selected_cells -= len(paused)  # Base planner counted all survivors.
        self._execution_paused = paused
        self._frontier_count = len(lanes)
        # Refresh only after real feedback; plain and metadata execution then
        # implement the same decision epochs.
        if any(lanes[k].readout is not None for k in chosen):
            self._epoch_keys = self._epoch_roots = None
        self.stage_planning_seconds += perf_counter() - started
        return selected

    def quiet_horizon(self, policies, groups, limit):
        if not self._budget_enabled:
            return super().quiet_horizon(policies, groups, limit)
        # In a feedback-free window retention, scores and active bands do not
        # change. A paused parent may nevertheless bound how far a child runs.
        selected = {lane.key for group in groups for lane in group}
        nodes = {node.key: node for p in policies for node in p.nodes.values()}
        bound = limit
        for group in groups:
            for lane in group:
                if lane.parent in nodes and lane.parent not in selected:
                    bound = min(bound, nodes[lane.parent].completed - lane.loop)
        if bound < 1:
            raise RuntimeError("A selected child cannot advance past a paused ancestor")
        self.stage_counts["dependency_quiet_caps"] += bound < limit
        return bound

    def account_quiet(self, policies, groups, extra):
        super().account_quiet(policies, groups, extra)
        if self._budget_enabled:
            selected = sum(map(len, groups))
            paused = self._frontier_count - selected
            self.eligible_cells += paused * extra
            self.paused_node_steps += paused * extra
            self.stage_counts["enabled_steps"] += extra
            self.stage_counts["reuse_steps"] += extra
            self.stage_counts["paused_row_steps"] += paused * extra

    def diagnostics(self):
        return dict(super().diagnostics(),
                    stage_budget=dict(config=asdict(self.stage_budget),
                                      decision_epoch="until feedback, root/frontier change or dependency block",
                                      selection_seconds=self.stage_planning_seconds,
                                      counters=self.stage_counts))
