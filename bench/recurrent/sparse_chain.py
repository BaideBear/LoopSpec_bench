"""Tree-free sparse correction of a recurrent speculative chain.

This is an explicit research policy derived from the dynamic linear-chain
primitive, not LoopFill: no suffix retrieval, path scores or tree pruning.
Only full-depth target readouts authorize commits. Separate coda timelines
are intentional; shared-coda is not silently imported from LoopCache.
"""
from .loopcache import LoopCacheDynamic
from .quiet import quiet_horizon, validate_quiet
from .runtime import Lane, Retention


class SparseFeedbackChain(LoopCacheDynamic):
    share_readout_cache = False

    def __init__(self, request, depth=32, draft_depth=8, *, progress_guard=False):
        if depth != 32 or draft_depth != 8 or request.sampling is not None:
            raise ValueError("Sparse chain qualification is greedy Huginn T32/D8")
        if type(progress_guard) is not bool:
            raise ValueError("Declare whether the progress guard is enabled")
        super().__init__(request, depth, draft_depth, margin=None)
        self.draft_depths = (8, 16, 24)
        self.progress_guard = progress_guard
        self.suppressed_readouts = self.draft_readouts = self.target_readouts = 0
        self.suppressed_invested_loops = 0

    def _suppress(self, index, end):
        if not self.progress_guard or index + 1 >= len(self.frontier):
            return False
        # The full target endpoint is never suppressed. At a draft endpoint,
        # compare sunk child progress with the parent's remaining target work.
        return self.frontier[index + 1].completed >= self.depth - end

    def plan(self):
        lanes = []
        for index, row in enumerate(self.frontier):
            end = row.completed + 1
            role = ("target" if end == self.depth else
                    "draft" if end in self.draft_depths and not self._suppress(index, end) else None)
            lanes.append(Lane(row.key, row.parent, row.position, row.token,
                              row.completed, role, topk=0))
        return tuple(lanes)

    def step(self, lanes, readouts):
        if len(lanes) != len(self.frontier) or any(
                lane.key != row.key or lane.loop != row.completed
                for row, lane in zip(self.frontier, lanes, strict=True)):
            raise ValueError("Sparse feedback must advance the whole causal chain")
        for index, lane in enumerate(lanes):
            if lane.readout == "draft":
                self.draft_readouts += 1
            elif lane.readout == "target":
                if index != 0:
                    raise ValueError("Sparse chain target completion is out of order")
                self.target_readouts += 1
            elif lane.loop + 1 in self.draft_depths:
                if not self._suppress(index, lane.loop + 1):
                    raise ValueError("Draft endpoint was skipped without its declared guard")
                self.suppressed_readouts += 1
                self.suppressed_invested_loops += self.frontier[index + 1].completed
        return super().step(lanes, readouts)

    def quiet_horizon(self, lanes, limit):
        return quiet_horizon(lanes, (*self.draft_depths, self.depth), limit)

    def step_quiet(self, lanes, iterations):
        validate_quiet(lanes, (*self.draft_depths, self.depth), iterations)
        if len(lanes) != len(self.frontier):
            raise ValueError("Sparse quiet window dropped part of the chain")
        for row, lane in zip(self.frontier, lanes, strict=True):
            if row.key != lane.key or row.completed != lane.loop:
                raise ValueError("Sparse quiet window changed cached progress")
            row.completed += iterations
        return Retention()


class SharedCodaFeedbackChain(SparseFeedbackChain):
    """Explicit attribution factor; it changes draft coda trajectories."""
    share_readout_cache = True


def diagnostics(policies):
    counters = ("draft_readouts", "target_readouts", "suppressed_readouts",
                "suppressed_invested_loops", "dynamic_replacements", "target_replacements")
    depths = list(policies[0].draft_depths) if policies else []
    if any(list(p.draft_depths) != depths for p in policies):
        raise ValueError("Report distinct checkpoint schedules separately")
    return dict(kind="sparse-linear-feedback-v1", target_depth=32, draft_depths=depths,
        progress_guard=policies[0].progress_guard if policies else None,
        guard="child_completed >= target_depth - current_draft_depth",
        tree=False, suffix=False,
        shared_coda=policies[0].share_readout_cache if policies else None,
        full_target_commit_required=True,
        maximum_chain_width=5,
        **{key:sum(getattr(p, key) for p in policies) for key in counters})
