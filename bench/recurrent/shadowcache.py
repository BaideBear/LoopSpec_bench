"""LoopCache active chains with a globally bounded, non-executing branch cache.

Draft decisions keep Method 1's argmax/current-child logit hysteresis. Cached
branches never execute until the same parent predicts their token again. Their
hidden/KV progress remains valid only while their complete token ancestry is
retained. This is a research policy, not a change to the LoopCache baseline.
"""
from heapq import heapify, heappop, heappush
from math import isfinite

from .loopcache import LoopCacheDynamic
from .runtime import Retention


class ShadowChain(LoopCacheDynamic):
    def __init__(self, request, depth, draft_depth, controller):
        if depth != 4:
            raise ValueError("Shadow cache currently qualifies only Ouro's independent per-loop KV")
        super().__init__(request, depth, draft_depth, margin=0.125)
        self.controller = controller
        self.pool = {}
        self.edges = {}
        self.chosen = {}
        self.gaps = {}
        self.restorations = self.restored_loops = self.evicted = 0
        self.detached = self.invalidated = 0

    def _birth(self, token, parent=None):
        node = super()._birth(token, parent)
        if not self.controller.cache_per_request:
            return node
        self.pool[node.key] = node
        if parent is not None:
            self.edges[parent.key, token] = node.key
        return node

    def _drop(self, keys):
        for key in keys:
            node = self.pool.pop(key)
            self.edges.pop((node.parent, node.token), None)
            self.chosen.pop(key, None)
            self.gaps.pop(key, None)
        # A selected edge can point to an evicted branch. Lookup checks pool
        # membership; it must never dereference that stale key.

    def step(self, lanes, readouts):
        if not self.controller.cache_per_request:
            # Preserve the baseline's physical trace, including NodeKey births,
            # cuts, earliest-conflict order and exact retention boundaries.
            return super().step(lanes, readouts)
        known = set(self.pool)
        for row in self.frontier:
            row.completed += 1
        for i, (row, lane) in enumerate(zip(self.frontier, lanes, strict=True)):
            if lane.readout is None or i + 1 >= self.width or len(self.output) + i >= self.request.max_new_tokens:
                continue
            decision = readouts[row.key]
            old_suffix = self.frontier[i + 1:]
            gap = 0.0
            if old_suffix:
                if decision.token == old_suffix[0].token:
                    continue
                if lane.readout == "draft":
                    gap = decision.advantage
                    if gap is None or not isfinite(gap) or gap < 0:
                        raise ValueError("Shadow cache requires a finite nonnegative current-child logit gap")
                    if gap < self.margin:
                        continue
                    self.dynamic_replacements += 1
                else:
                    self.target_replacements += 1
                self.detached += len(old_suffix)
                for node in old_suffix:
                    self.gaps[node.key] = gap
            key = self.edges.get((row.key, decision.token))
            child = self.pool.get(key)
            if child is None:
                child = self._birth(decision.token, row)
            else:
                self.restorations += 1
            self.chosen[row.key] = child.key
            suffix = []
            limit = min(self.width, self.request.max_new_tokens - len(self.output) + 1) - i - 1
            while child is not None and len(suffix) < limit:
                suffix.append(child)
                self.restored_loops += child.completed
                child = self.pool.get(self.chosen.get(child.key))
            self.frontier[i + 1:] = suffix
            self.controller.dirty = True
            break
        verified = ()
        if self.frontier[0].completed == self.depth:
            root = self.frontier.pop(0)
            verified = (root.key,)
            self._append(readouts[root.key].token)
            if self.stop is not None:
                self.frontier.clear()
                self._drop(tuple(self.pool))
            else:
                # Target commits invalidate every branch outside the chosen
                # next-root subtree, including descendants of cached nodes.
                new_root = self.frontier[0].key
                reachable = {new_root}
                for node in sorted(self.pool.values(), key=lambda n: n.position):
                    if node.parent in reachable:
                        reachable.add(node.key)
                removed = set(self.pool).difference(reachable)
                self.invalidated += len(removed.difference(verified))
                self._drop(removed)
            self.controller.dirty = True
        discarded = known.difference(self.pool, verified)
        return Retention(verified, tuple(sorted(discarded)))


class ShadowCacheController:
    """Share cached-node residency, reserving every active chain first.

    Evict low-value leaves first to preserve complete ancestry. The heuristic
    completed_loops/(1+last_replacement_logit_gap) is not an acceptance
    probability; no vocabulary softmax or extra model execution is requested.
    """

    def __init__(self, depth, draft_depth, *, cache_per_request=2, allocation="global"):
        if type(cache_per_request) is not int or cache_per_request < 0 or allocation not in ("global", "independent"):
            raise ValueError("Invalid shadow cache budget or allocation")
        self.depth, self.draft_depth = depth, draft_depth
        self.cache_per_request, self.allocation = cache_per_request, allocation
        self.policies = []
        self.dirty = True
        self.last_active = ()
        self.prepares = self.selection_passes = self.peak_cached = 0
        self.borrowing_passes = self.peak_request_cached = 0
        self.trace = []

    def make_policy(self, request):
        policy = ShadowChain(request, self.depth, self.draft_depth, self)
        self.policies.append(policy)
        self.dirty = True
        return policy

    def prepare(self, policies):
        self.prepares += 1
        ids = tuple(p.request.request_id for p in policies)
        if not self.cache_per_request or not self.dirty and ids == self.last_active:
            return Retention()
        self.dirty, self.last_active = False, ids
        self.selection_passes += 1
        discarded = []
        groups = (policies,) if self.allocation == "global" else ((p,) for p in policies)
        for group in groups:
            budget = len(group) * self.cache_per_request
            cached = {}
            for p in group:
                active = {n.key for n in p.frontier}
                cached.update((key, (p, node)) for key, node in p.pool.items() if key not in active)
            children = dict.fromkeys(cached, 0)
            for p, node in cached.values():
                if node.parent in children:
                    children[node.parent] += 1
            def priority(key):
                p, node = cached[key]
                return node.completed / (1 + p.gaps.get(key, 0.0)), key
            leaves = [priority(key) for key, count in children.items() if not count]
            heapify(leaves)
            while len(cached) > budget:
                _, key = heappop(leaves)
                p, node = cached.pop(key)
                parent = node.parent
                p._drop((key,))
                p.evicted += 1
                discarded.append(key)
                if parent in cached:
                    children[parent] -= 1
                    if not children[parent]:
                        heappush(leaves, priority(parent))
        counts = {p.request.request_id: len(p.pool) - len(p.frontier) for p in policies}
        total = sum(counts.values())
        self.peak_cached = max(self.peak_cached, total)
        request_peak = max(counts.values(), default=0)
        self.peak_request_cached = max(self.peak_request_cached, request_peak)
        self.borrowing_passes += request_peak > self.cache_per_request
        if total and len(self.trace) < 24:
            self.trace.append(dict(active=len(policies), budget=len(policies)*self.cache_per_request,
                                   cached=total, per_request=counts))
        return Retention(discarded=tuple(sorted(discarded)))

    def plan(self, policies):
        return tuple(p.plan() for p in policies)

    def observe(self, policies, groups, elapsed):
        pass

    def diagnostics(self):
        return dict(kind="loopcache-active-chain-shadow-cache-v1", allocation=self.allocation,
                    cache_per_request=self.cache_per_request, margin=0.125,
                    executes_cached_branches=False, confidence="current-child-logit-gap",
                    prepares=self.prepares, selection_passes=self.selection_passes,
                    borrowing_passes=self.borrowing_passes, peak_request_cached=self.peak_request_cached,
                    peak_cached_nodes=self.peak_cached, trace=self.trace,
                    **{k: sum(getattr(p, k) for p in self.policies) for k in
                       ("restorations", "restored_loops", "evicted", "detached", "invalidated",
                        "dynamic_replacements", "target_replacements")})
