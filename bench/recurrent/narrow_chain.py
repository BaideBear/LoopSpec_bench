"""Cheap Method-1 feedback with single-path, local-history suffix lookahead.

Suffix nodes may be born together, so target-complete nodes must commit in
causal order within a pass. No draft or retrieved token is ever committed
without its own full-depth readout under the verified input ancestry.
"""
from .loopcache import LoopCacheDynamic
from .runtime import Lane, Retention
from .suffix import LocalSuffixIndex, best_suffix_tree


class NarrowSuffixChain(LoopCacheDynamic):
    def __init__(self, request, depth, draft_depth, *, lookahead=4):
        if depth != 4:
            raise ValueError("Narrow suffix chain currently qualifies only Ouro per-loop KV")
        if type(lookahead) is not int or not 0 <= lookahead <= 4:
            raise ValueError("Narrow suffix lookahead must be an integer in 0..4")
        super().__init__(request, depth, draft_depth, margin=.125)
        self.lookahead = lookahead
        self.index = LocalSuffixIndex(request.prompt) if lookahead else None
        self.targets = {}
        self.queries = self.hits = self.seeded_nodes = 0
        self.completed_targets = self.discarded_complete_targets = 0
        self.cascade_passes = self.cascade_extra_commits = self.max_commit_burst = 0
        self.seed_trace = []
        self.commit_trace = []

    def _append(self, token):
        super()._append(token)
        if self.index is not None:
            self.index.append(token)

    def start(self, first_token):
        super().start(first_token)
        if self.lookahead and self.stop is None:
            self._seed()

    def _seed(self):
        limit = min(self.width, self.request.max_new_tokens - len(self.output) + 1)
        budget = min(self.lookahead, limit - len(self.frontier))
        if budget <= 0:
            return
        # The root is the last committed output token. Its token is already
        # present in local history; append only speculative descendants.
        query = self.request.prompt + tuple(self.output) + tuple(n.token for n in self.frontier[1:])
        self.queries += 1
        tree = best_suffix_tree(query, self.index, (), budget, max_suffix=64)
        prefix = ()
        added = []
        for _ in range(budget):
            choices = [edge for edge in tree if edge.path[:-1] == prefix]
            if not choices:
                break
            edge = min(choices, key=lambda edge: (-edge.score, edge.path))
            node = self._birth(edge.path[-1], self.frontier[-1])
            self._seed_weight(node.key, edge.probability)
            self.frontier.append(node)
            added.append(node.key)
            prefix = edge.path
        if added:
            self.hits += 1
            self.seeded_nodes += len(added)
            if len(self.seed_trace) < 12:
                self.seed_trace.append(dict(output_length=len(self.output), nodes=added,
                                            tokens=list(prefix), width=len(self.frontier),
                                            local_history_length=len(self.request.prompt)+len(self.output)))

    def _seed_weight(self, key, probability):
        pass

    def plan(self):
        if not self.lookahead:
            return super().plan()
        result = []
        for i, row in enumerate(self.frontier):
            if row.completed >= self.depth:
                continue
            end = row.completed + 1
            role = "target" if end == self.depth else "draft" if end in self.draft_depths else None
            compare = self.frontier[i+1].token if role == "draft" and i+1 < len(self.frontier) else None
            result.append(Lane(row.key, row.parent, row.position, row.token, row.completed,
                               role, topk=0, compare_token=compare))
        return tuple(result)

    def step(self, lanes, readouts):
        if not self.lookahead:
            return super().step(lanes, readouts)
        old = {row.key for row in self.frontier}
        by_key = {row.key: row for row in self.frontier}
        for lane in lanes:
            row = by_key[lane.key]
            if row.completed != lane.loop:
                raise ValueError("Narrow chain advanced an inconsistent cached depth")
            row.completed += 1
            if lane.readout == "target":
                self.targets[row.key] = readouts[row.key].token
                self.completed_targets += 1
        for i, row in enumerate(self.frontier):
            decision = readouts.get(row.key)
            if decision is None or i+1 >= self.width or len(self.output)+i >= self.request.max_new_tokens:
                continue
            if i+1 < len(self.frontier):
                if decision.token == self.frontier[i+1].token:
                    continue
                if row.completed != self.depth:
                    if decision.advantage is None:
                        raise ValueError("Narrow chain margin needs the existing child's logit")
                    if decision.advantage < self.margin:
                        continue
                    self.dynamic_replacements += 1
                else:
                    self.target_replacements += 1
            self.frontier[i+1:] = [self._birth(decision.token, row)]
            break
        verified = []
        witnesses = []
        while self.frontier and self.frontier[0].completed == self.depth:
            root = self.frontier.pop(0)
            token = self.targets[root.key]
            verified.append(root.key)
            witnesses.append(dict(key=root.key, parent=root.parent, position=root.position,
                                  input_token=root.token, token=token, completed=root.completed))
            self._append(token)
            if self.stop is not None:
                self.frontier.clear()
                break
            if self.frontier:
                if self.frontier[0].parent != root.key or self.frontier[0].token != token:
                    raise ValueError("Target cascade attempted an incompatible token ancestry")
            else:
                self.frontier.append(self._birth(token, root))
        count = len(verified)
        self.max_commit_burst = max(self.max_commit_burst, count)
        if count > 1:
            self.cascade_passes += 1
            self.cascade_extra_commits += count - 1
            if len(self.commit_trace) < 12:
                self.commit_trace.append(dict(output_length=len(self.output), verified=witnesses))
        keep = {row.key for row in self.frontier}
        discarded = old.difference(verified, keep)
        self.discarded_complete_targets += len(discarded.intersection(self.targets))
        self.targets = {key: token for key, token in self.targets.items() if key in keep}
        if self.stop is None:
            self._seed()
        return Retention(tuple(verified), tuple(sorted(discarded)))


def narrow_diagnostics(policies):
    counters = ('queries', 'hits', 'seeded_nodes', 'completed_targets', 'discarded_complete_targets',
                'cascade_passes', 'cascade_extra_commits', 'dynamic_replacements', 'target_replacements')
    return dict(kind="narrow-suffix-chain-v1", lookahead=policies[0].lookahead if policies else 0,
                target_depth=policies[0].depth if policies else 4,
                draft_depths=list(policies[0].draft_depths) if policies else [],
                maximum_chain_width=max((p.width for p in policies), default=0),
                history="prompt_and_committed_only", feedback="argmax_current_child_logit_gap",
                margin=.125, allocation="per_request_single_path_not_global",
                max_commit_burst=max((p.max_commit_burst for p in policies), default=0),
                seed_trace=[dict(request=p.request.request_id, **e) for p in policies for e in p.seed_trace][:24],
                commit_trace=[dict(request=p.request.request_id, **e) for p in policies for e in p.commit_trace][:24],
                **{key: sum(getattr(p, key) for p in policies) for key in counters})
