"""Keep invested cross-depth alternatives only in spare unary-pipeline budget.

exp(-gap) is a ranking proxy, never a calibrated acceptance probability.
Every exact root and its primary path precedes these optional alternatives.
"""
from dataclasses import replace
from math import exp, isfinite, nextafter

from .forest import ForestConfig, ForestController, ForestTree


class AmbiguityTree(ForestTree):
    def __init__(self, *args, ambiguity_margin, **kwargs):
        super().__init__(*args, **kwargs)
        self.topk = 0
        self.ambiguity_margin = ambiguity_margin
        self.comparisons = {}
        self.ambiguity_events = []
        self.pending_targets = {}
        self.pending_prepare = []
        self.ambiguity_counts = dict(reads=0, stale=0, agreements=0, disagreements=0, offered=0)
        original = self._commit_hook

        def on_commit(root, token):
            for event in self.pending_targets.pop(root.key, ()):
                event['target_token'] = token
            original(root, token)
        self._commit_hook = on_commit

    def _gate_feedback(self, lanes):
        self.comparisons.clear()
        advancing = {lane.key for lane in lanes}
        selected = []
        for lane in lanes:
            if lane.readout == 'draft':
                children = [self.nodes[key] for key in self.nodes[lane.key].children.values()
                            if self.nodes[key].completed > 0 or key in advancing]
                if children:
                    child = min(children, key=lambda n: (-n.completed, n.key))
                    lane = replace(lane, compare_token=child.token)
                    self.comparisons[lane.key] = (child.key, lane.loop + 1, child.completed)
            selected.append(lane)
        return tuple(selected)

    def _shallow(self, node, readout):
        if not self.budget or not self._candidate_allowed(node):
            return
        if readout.top:
            raise ValueError('Ambiguity readout requires argmax and an exact old-child gap, without Top2')
        winner = readout.token
        comparison = self.comparisons.pop(node.key, None)
        optional = None
        if comparison is not None:
            counts = self.ambiguity_counts; counts['reads'] += 1
            key, checkpoint, invested = comparison
            child = self.nodes.get(key)
            if (node.completed != checkpoint or child is None or child.parent != node.key
                    or node.children.get(child.token) != key or child.completed < 1):
                counts['stale'] += 1
            else:
                gap = readout.advantage
                if gap is None or not isfinite(gap) or gap < 0:
                    raise ValueError('Ambiguity feedback requires a finite nonnegative exact logit gap')
                if child.token == winner:
                    counts['agreements'] += 1
                else:
                    counts['disagreements'] += 1
                    offered = gap < self.ambiguity_margin
                    # Strictly below one even at an exact tie: optional paths
                    # must never displace a primary path through heap tie order.
                    weight = min(exp(-gap), nextafter(1.0, 0.0)) if offered else 0.0
                    event = dict(parent=node.key, child=key, checkpoint=checkpoint,
                        old_token=child.token, new_token=winner, gap=gap, offered=offered, weight=weight,
                        child_loops_at_plan=invested, child_loops_at_readout=child.completed,
                        survived_next_prepare=None, child_became_verified_root=None,
                        prepare_observation=None,
                        target_token=None, parent_discarded_before_target=False)
                    self.ambiguity_events.append(event)
                    self.pending_targets.setdefault(node.key, []).append(event)
                    if offered:
                        counts['offered'] += 1; optional = key, weight
                        self.pending_prepare.append(event)
        for token, key in node.children.items():
            self.nodes[key].weight = 1.0 if token == winner else 0.0
        if optional is not None:
            self.nodes[optional[0]].weight = optional[1]
        counts = self.generation_counts.setdefault(node.completed,
            dict(wait=0, extend=0, fork=0, proposed=0, created=0))
        counts['extend'] += 1; counts['proposed'] += 1
        before = self._next_node
        origin = ('shallow', node.completed, 1) if self.emissions is not None else None
        child = self._new(winner, node, 1.0, origin=origin)
        child.shallow_seen = True
        if origin is not None: self._record_proposal(child)
        counts['created'] += self._next_node - before

    def _retain(self, keep):
        super()._retain(keep)
        if self.pending_targets:
            for key in self.pending_targets.keys() - self.nodes.keys():
                for event in self.pending_targets.pop(key):
                    event['parent_discarded_before_target'] = True
        if self.root is None and self.pending_prepare:
            for event in self.pending_prepare:
                event.update(survived_next_prepare=False, child_became_verified_root=False,
                             prepare_observation='terminated_before_next_prepare')
            self.pending_prepare.clear()

    def primary_path(self):
        path = []
        node = self.nodes[self.root]
        while True:
            children = [self.nodes[key] for key in node.children.values() if self.nodes[key].weight == 1.0]
            if len(children) > 1:
                raise RuntimeError('Ambiguity tree has multiple primary children')
            if not children: return tuple(path)
            node = children[0]; path.append(node.key)

    def finish_prepare(self):
        for event in self.pending_prepare:
            event['survived_next_prepare'] = event['child'] in self.nodes
            event['child_became_verified_root'] = self.root == event['child']
            event['prepare_observation'] = 'next_prepare'
        self.pending_prepare.clear()


class AmbiguityController(ForestController):
    def __init__(self, depth=4, *, margin=.125, allocation='global', fast_plan=False, loopfill=None):
        if depth != 4 or type(margin) not in (int, float) or not isfinite(margin) or margin < 0:
            raise ValueError('Ambiguity control requires Ouro T4 and a finite nonnegative margin')
        options = dict(nodes=16, indexed=True, topk=2, suffix_budget=0, scale=.7, requery=True)
        options.update(loopfill or {})
        if options['suffix_budget'] != 0: raise ValueError('Ambiguity control cannot retrieve suffix branches')
        config = ForestConfig(4, prune_nodes=3, allocation=allocation, branching='single',
            min_confidence=1e-300, readout_depths=(1, 2, 3), fast_prepare=True,
            fast_plan=fast_plan, event_accounting=True)
        super().__init__(depth, (1, 2, 3), config=config, loopfill=options)
        self.margin = margin
        self.ambiguity_budget = dict(steps=0, borrowing_passes=0, borrowed_optional_nodes=0,
                                    optional_candidate_steps=0, executed_passes=0,
                                    executed_borrowing_passes=0, executed_borrowed_cells=0,
                                    executed_optional_cells=0, trace=[])
        self._primary_for_step = {}

    def make_policy(self, request):
        p = AmbiguityTree(request, self.depth, self.draft_depths, defer_pruning=True,
            generation=self.generation, fast_plan=self.config.fast_plan, event_accounting=True,
            ambiguity_margin=self.margin, **self.loopfill)
        self.trees[request.request_id] = p
        p.account_suffix_work = False
        return p

    def prepare(self, policies):
        primary = {p.request.request_id: p.primary_path() for p in policies}
        self._primary_for_step = {p.request.request_id: {p.root, *primary[p.request.request_id]} for p in policies}
        if any(len(path) > 3 for path in primary.values()):
            raise RuntimeError('Primary pipeline exceeds its analytical three-candidate bound')
        delta = super().prepare(policies)
        sizes = {p.request.request_id: len(p.nodes) - 1 for p in policies}
        if sum(sizes.values()) > 3 * len(policies): raise RuntimeError('Shared ambiguity budget exceeded')
        for p in policies:
            if p.root not in p.nodes or not set(primary[p.request.request_id]) <= p.nodes.keys():
                raise RuntimeError('Optional ambiguity displaced an exact root or primary path')
            p.finish_prepare()
        borrowed = sum(max(0, n - 3) for n in sizes.values())
        if self.config.allocation == 'independent' and borrowed:
            raise RuntimeError('Independent ambiguity control borrowed another request budget')
        optional = sum(sizes.values()) - sum(map(len, primary.values()))
        state = self.ambiguity_budget
        state['steps'] += 1; state['optional_candidate_steps'] += optional
        state['borrowing_passes'] += bool(borrowed); state['borrowed_optional_nodes'] += borrowed
        if borrowed or state['steps'] % 16 == 1:
            state['trace'].append(dict(step=state['steps'], active=len(policies), budget=3*len(policies),
                per_request=sizes, primary={k: len(v) for k, v in primary.items()},
                optional=optional, borrowed=borrowed, all_primary_paths_preserved=True))
        return delta

    def observe(self, policies, groups, elapsed):
        super().observe(policies, groups, elapsed)
        borrowed = sum(max(0, len(group) - 4) for group in groups)
        optional = sum(lane.key not in self._primary_for_step[p.request.request_id]
                       for p, group in zip(policies, groups, strict=True) for lane in group)
        state = self.ambiguity_budget
        state['executed_passes'] += 1
        state['executed_borrowing_passes'] += bool(borrowed)
        state['executed_borrowed_cells'] += borrowed
        state['executed_optional_cells'] += optional
        if self.config.allocation == 'independent' and borrowed:
            raise RuntimeError('Independent ambiguity control executed borrowed rows')

    def diagnostics(self):
        result = super().diagnostics()
        result.update(draft_score_kind='unit_primary_and_exp_exact_logit_gap_proxy',
            ambiguity_margin=self.margin, ambiguity_budget=self.ambiguity_budget,
            ambiguity_feedback={k: p.ambiguity_counts for k, p in self.trees.items()},
            ambiguity_events={k: p.ambiguity_events for k, p in self.trees.items()})
        return result
