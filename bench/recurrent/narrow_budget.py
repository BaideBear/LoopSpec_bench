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

    def __init__(self, depth, draft_depth, *, allocation="global", cells_per_request=3):
        if depth != 4 or allocation not in ("global", "independent") or cells_per_request != 3:
            raise ValueError("Narrow budget currently qualifies Ouro with a fixed three-cell geometry")
        self.depth, self.draft_depth = depth, draft_depth
        self.allocation, self.cells_per_request = allocation, cells_per_request
        self.policies = []
        self.steps = self.candidate_cells = self.selected_cells = self.paused_node_steps = 0
        self.root_cells = 0
        self.resumed_nodes = self.resume_progress = self.borrowing_passes = self.max_rows = 0
        self.paused = {}
        self.trace = []

    def make_policy(self, request):
        policy = FeedbackNarrowChain(request, self.depth, self.draft_depth)
        self.policies.append(policy)
        return policy

    @staticmethod
    def _select(policies, plans, budget):
        nodes = {n.key: n for p in policies for n in p.frontier}
        rows = {lane.key: lane for plan in plans for lane in plan}
        selected = {plan[0].key for plan in plans}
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

    def plan(self, policies):
        plans = tuple(p.plan() for p in policies)
        if any(not plan or plan[0].key != p.frontier[0].key for p, plan in zip(policies, plans, strict=True)):
            raise ValueError("Narrow budget requires a ready exact root for every request")
        if self.allocation == "global":
            selected, scores = self._select(policies, plans, len(policies)*self.cells_per_request)
        else:
            selected, scores = set(), {}
            for policy, plan in zip(policies, plans, strict=True):
                keys, values = self._select((policy,), (plan,), self.cells_per_request)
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
        self.paused_node_steps += len(all_lanes)-width
        self.max_rows = max(self.max_rows, width)
        counts = {p.request.request_id: len(group) for p, group in zip(policies, groups, strict=True)}
        borrowing = any(n > self.cells_per_request for n in counts.values())
        self.borrowing_passes += borrowing
        if len(self.trace) < 24 and (width < len(all_lanes) or borrowing):
            nodes = {n.key: n for p in policies for n in p.frontier}
            roots = {plan[0].key for plan in plans}
            witnesses = []
            for key in sorted(selected)[:4]:
                lane = all_lanes[key]
                parent = nodes.get(lane.parent)
                witnesses.append(dict(key=key, parent=lane.parent, loop=lane.loop, score=scores[key],
                    exact_root=key in roots, parent_completed=parent.completed if parent is not None else None,
                    parent_selected=lane.parent in selected))
            self.trace.append(dict(step=self.steps, active=len(policies), budget=len(policies)*self.cells_per_request,
                candidates=len(all_lanes), selected=width, per_request=counts,
                all_exact_roots_selected=roots.issubset(selected), witnesses=witnesses,
                min_selected_score=min((scores[k] for k in selected if scores[k] < 1), default=1.)))
        return groups

    def observe(self, policies, groups, elapsed):
        pass

    def diagnostics(self):
        return dict(kind="narrow-feedback-budget-v1", allocation=self.allocation, cells_per_request=3,
                    confidence="suffix_frequency_and_cross_depth_winner_gap_rank_not_probability",
                    mandatory="one_exact_root_per_request", steps=self.steps,
                    candidate_cells=self.candidate_cells, selected_cells=self.selected_cells,
                    root_cells=self.root_cells,
                    paused_node_steps=self.paused_node_steps, resumed_nodes=self.resumed_nodes,
                    resume_progress=self.resume_progress, borrowing_passes=self.borrowing_passes,
                    max_rows=self.max_rows, trace=self.trace,
                    feedback_agreements=sum(p.feedback_agreements for p in self.policies),
                    feedback_disagreements=sum(p.feedback_disagreements for p in self.policies))
