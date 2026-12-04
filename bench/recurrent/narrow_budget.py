"""Draft-feedback allocation for resumable narrow chains across requests."""
from heapq import heappush, heappop
from math import exp, isfinite

from .narrow_chain import NarrowSuffixChain


class FeedbackNarrowChain(NarrowSuffixChain):
    def __init__(self, request, depth, draft_depth):
        super().__init__(request, depth, draft_depth)
        self.weights = {}
        self.feedback_agreements = self.feedback_disagreements = 0

    def _seed_weight(self, key, probability):
        self.weights[key] = probability

    def step(self, lanes, readouts):
        delta = super().step(lanes, readouts)
        self.weights = {node.key: self.weights.get(node.key, 1.) for node in self.frontier}
        for node in self.frontier[1:]:
            feedback = readouts.get(node.parent)
            if feedback is None:
                continue
            if feedback.token == node.token:
                # Agreement at a later checkpoint outranks an unconfirmed
                # retrieved edge. One is a ranking value, not probability 1.
                self.weights[node.key] = 1.
                self.feedback_agreements += 1
            elif feedback.advantage is not None:
                gap = feedback.advantage
                if not isfinite(gap) or gap < 0:
                    raise ValueError("Feedback budget requires finite nonnegative logit gains")
                self.weights[node.key] = exp(-gap)
                self.feedback_disagreements += 1
        return delta


class NarrowBudgetController:
    """Reserve exact roots, then rank causally ready cells under one budget.

    Three cells per active request is a fixed comparison geometry, not a
    calibrated hardware optimum. Both global and equal-budget controls share
    the same confidence rule, stored state and single-path candidate source.
    """

    def __init__(self, depth, draft_depth, *, allocation="global", cells_per_request=3, protect_prefix=False):
        if depth != 4 or allocation not in ("global", "independent") or cells_per_request != 3:
            raise ValueError("Narrow budget currently qualifies Ouro with a fixed three-cell geometry")
        self.depth, self.draft_depth = depth, draft_depth
        self.allocation, self.cells_per_request = allocation, cells_per_request
        if type(protect_prefix) is not bool:
            raise ValueError("Prefix protection requires an explicit boolean")
        self.protect_prefix = protect_prefix
        self.policies = []
        self.steps = self.candidate_cells = self.selected_cells = self.paused_node_steps = 0
        self.root_cells = 0
        self.protected_cells = self.expansion_passes = self.expansion_cells = 0
        self.invested_candidates = self.invested_paused = self.unit_rank_paused = 0
        self.resumed_nodes = self.resume_progress = self.borrowing_passes = self.max_rows = 0
        self.paused = {}
        self.trace = []

    def make_policy(self, request):
        policy = FeedbackNarrowChain(request, self.depth, self.draft_depth)
        self.policies.append(policy)
        return policy

    @staticmethod
    def _select(policies, plans, budget, mandatory=None):
        nodes = {n.key: n for p in policies for n in p.frontier}
        rows = {lane.key: lane for plan in plans for lane in plan}
        selected = {plan[0].key for plan in plans} if mandatory is None else set(mandatory)
        scores, ranks = {}, {}
        for p, plan in zip(policies, plans, strict=True):
            score = 1.
            for rank, node in enumerate(p.frontier):
                if rank:
                    score *= p.weights.get(node.key, 1.)
                scores[node.key], ranks[node.key] = score, rank
        pending = set(rows).difference(selected)
        frontier = []
        queued = set()

        def enqueue(key):
            if key not in pending or key in queued:
                return
            lane = rows[key]
            parent = nodes.get(lane.parent)
            ready = parent is None or parent.completed > lane.loop or (
                parent.completed == lane.loop and parent.key in selected)
            if ready:
                heappush(frontier, (-scores[key], -lane.loop, ranks[key], key))
                queued.add(key)
        for key in pending:
            enqueue(key)
        children = {}
        for lane in rows.values():
            children[lane.parent] = lane.key
        while frontier and len(selected) < budget:
            _, _, _, key = heappop(frontier)
            selected.add(key)
            pending.remove(key)
            child = children.get(key)
            if child is not None:
                enqueue(child)
        return selected, scores

    @staticmethod
    def _protected(policy, plan):
        keep = {plan[0].key}
        for node in policy.frontier[1:]:
            # Admission backpressure must not interrupt the invested prefix.
            # Unit rank can also admit an unstarted edge; it is not a claim
            # that the suffix token has acceptance probability one.
            if node.completed or policy.weights.get(node.key, 1.) == 1.:
                keep.add(node.key)
            else:
                break
        return keep

    def plan(self, policies):
        plans = tuple(p.plan() for p in policies)
        if any(not plan or plan[0].key != p.frontier[0].key for p, plan in zip(policies, plans, strict=True)):
            raise ValueError("Narrow budget requires a ready exact root for every request")
        protected = [self._protected(p, plan) if self.protect_prefix else {plan[0].key}
                     for p, plan in zip(policies, plans, strict=True)]
        mandatory = set().union(*protected)
        budget = max(len(policies)*self.cells_per_request, len(mandatory))
        quotas = [self.cells_per_request]*len(policies)
        if self.protect_prefix and self.allocation == 'independent':
            # Same global envelope in both controls. Reserve protected work,
            # then share remaining optional quotas equally up to three each.
            quotas = list(map(len, protected))
            left = budget-sum(quotas)
            for _ in range(self.cells_per_request-1):
                for offset in range(len(policies)):
                    i = (offset+self.steps)%len(policies)
                    if left and quotas[i] < min(self.cells_per_request, len(plans[i])):
                        quotas[i] += 1
                        left -= 1
        if self.allocation == "global":
            selected, scores = self._select(policies, plans, budget, mandatory if self.protect_prefix else None)
        else:
            selected, scores = set(), {}
            for i, (policy, plan) in enumerate(zip(policies, plans, strict=True)):
                keys, values = self._select((policy,), (plan,), quotas[i], protected[i] if self.protect_prefix else None)
                selected.update(keys);scores.update(values)
        groups = tuple(tuple(lane for lane in plan if lane.key in selected) for plan in plans)
        all_lanes = {lane.key: lane for plan in plans for lane in plan}
        self.paused = {key: progress for key, progress in self.paused.items() if key in all_lanes}
        for key, lane in all_lanes.items():
            if key in selected:
                if key in self.paused:
                    old = self.paused.pop(key)
                    if old != lane.loop:
                        raise ValueError("Paused narrow node changed its cached progress")
                    self.resumed_nodes += 1
                    self.resume_progress += old
            else:
                self.paused.setdefault(key, lane.loop)
        width = sum(map(len, groups))
        self.steps += 1
        self.candidate_cells += len(all_lanes)
        self.selected_cells += width
        self.root_cells += len(policies)
        self.protected_cells += len(mandatory)
        self.expansion_passes += budget > len(policies)*self.cells_per_request
        self.expansion_cells += budget-len(policies)*self.cells_per_request
        nodes = {n.key: n for p in policies for n in p.frontier}
        self.invested_candidates += sum(nodes[k].completed > 0 for k in all_lanes)
        self.invested_paused += sum(nodes[k].completed > 0 for k in all_lanes if k not in selected)
        self.unit_rank_paused += sum(scores[k] == 1. for k in all_lanes if k not in selected)
        self.paused_node_steps += len(all_lanes)-width
        self.max_rows = max(self.max_rows, width)
        counts = {p.request.request_id: len(group) for p, group in zip(policies, groups, strict=True)}
        borrowing = any(n > max(self.cells_per_request, len(keep))
                        for n, keep in zip(counts.values(), protected, strict=True)) if self.protect_prefix else any(
                            n > self.cells_per_request for n in counts.values())
        self.borrowing_passes += borrowing
        if len(self.trace) < 24 and (width < len(all_lanes) or borrowing or
                self.protect_prefix and budget > len(policies)*self.cells_per_request):
            nodes = {n.key: n for p in policies for n in p.frontier}
            roots = {plan[0].key for plan in plans}
            witnesses = []
            for key in sorted(selected)[:4]:
                lane = all_lanes[key]
                parent = nodes.get(lane.parent)
                witnesses.append(dict(key=key, parent=lane.parent, loop=lane.loop, score=scores[key],
                    exact_root=key in roots, parent_completed=parent.completed if parent is not None else None,
                    parent_selected=lane.parent in selected))
            event = dict(step=self.steps, active=len(policies), budget=budget,
                candidates=len(all_lanes), selected=width, per_request=counts,
                all_exact_roots_selected=roots.issubset(selected), witnesses=witnesses,
                min_selected_score=min((scores[k] for k in selected if scores[k] < 1), default=1.))
            if self.protect_prefix:
                event.update(base_budget=len(policies)*self.cells_per_request,
                    protected_per_request={p.request.request_id: len(keys) for p, keys in zip(policies, protected, strict=True)},
                    all_protected_selected=mandatory.issubset(selected),
                    optional_quotas={p.request.request_id:q for p,q in zip(policies,quotas,strict=True)} if self.allocation=='independent' else None)
            self.trace.append(event)
        return groups

    def observe(self, policies, groups, elapsed):
        pass

    def diagnostics(self):
        state = dict(kind="narrow-feedback-budget-v2" if self.protect_prefix else "narrow-feedback-budget-v1",
                    allocation=self.allocation, cells_per_request=3,
                    confidence="suffix_frequency_and_cross_depth_winner_gap_rank_not_probability",
                    mandatory="one_exact_root_per_request", steps=self.steps,
                    candidate_cells=self.candidate_cells, selected_cells=self.selected_cells,
                    root_cells=self.root_cells,
                    paused_node_steps=self.paused_node_steps, resumed_nodes=self.resumed_nodes,
                    resume_progress=self.resume_progress, borrowing_passes=self.borrowing_passes,
                    max_rows=self.max_rows, trace=self.trace,
                    feedback_agreements=sum(p.feedback_agreements for p in self.policies),
                    feedback_disagreements=sum(p.feedback_disagreements for p in self.policies))
        state.update(protection='invested_or_unit_rank_prefix' if self.protect_prefix else 'none',
            protected_cells=self.protected_cells, expansion_passes=self.expansion_passes, expansion_cells=self.expansion_cells,
            invested_candidates=self.invested_candidates, invested_paused=self.invested_paused,
            unit_rank_paused=self.unit_rank_paused)
        return state
