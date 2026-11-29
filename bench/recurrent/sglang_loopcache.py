"""Opt-in fixed-batch LoopCache M2/M3 diagnostic on the shared SGLang arena."""
from dataclasses import dataclass, field
from time import perf_counter

import torch

from .loopcache_cyclic import LoopCacheCyclic, CyclicReadout, coda_views, core_views
from .runtime import Prefill, RequestResult, RunResult
from .sglang_compat import DecodeRow
from .sglang_cyclic import IndexedLayer, lower_cyclic_layer


@dataclass(slots=True)
class _State:
    slot: int
    initial: torch.Tensor | None = None
    injected: torch.Tensor | None = None
    trusted: torch.Tensor | None = None
    spec: torch.Tensor | None = None
    private_slot: int | None = None
    private_loops: set[int] = field(default_factory=set)


class _CyclicBatch:
    def __init__(self, executor, gates):
        self.arena, self.bridge = executor, executor.bridge
        self.layers = executor.model.attention_layers
        self.gates = gates
        self.huginn = bool(self.layers["pre"])
        self.coda_timeline = executor.coda_group[executor.depth] if self.huginn else None
        self.nodes: dict[tuple[str, int], _State] = {}

    def _timeline(self, timeline, slots):
        start = timeline * self.arena.capacity
        return self.arena._phys(start + slot for slot in slots)

    def _logical_path(self, plan):
        seq = self.arena.sequences[plan.lineage[0][0]]
        if len(seq.prefix) != plan.base:
            raise ValueError("Cyclic logical path does not match the committed prefix")
        return [*seq.prefix, *(self.nodes[key].slot for key in plan.lineage)]

    def _birth(self, plans):
        fresh, paths = [], []
        for plan in plans:
            # A fresh token may appear in both branches; evaluate prelude once.
            by_key = {row.key: row for row in plan.rows if row.fresh}
            if len(by_key) > 1 or any(key in self.nodes for key in by_key):
                raise ValueError("Unexpected cyclic birth pattern")
            for key in by_key:
                self.nodes[key] = _State(self.arena._allocate(1)[0])
            if by_key:
                row = next(iter(by_key.values()))
                fresh.append(row)
                if self.huginn:
                    path = self._logical_path(plan)[:row.position + 1]
                    paths.append(DecodeRow(row.key[0], row.token, row.position,
                                           self._timeline(self.arena.prelude_timeline, path)))
        if not fresh:
            return
        if self.huginn:
            pre = self.bridge.prelude(rows=paths)
            for row, hidden, injected in zip(fresh, pre.hidden, pre.injected, strict=True):
                self.nodes[row.key].initial = hidden
                self.nodes[row.key].injected = injected
        else:
            embeddings = self.arena.model.pre_executor.embed_tokens(
                self.arena._indices([row.token for row in fresh]))
            for row, hidden in zip(fresh, embeddings, strict=True):
                self.nodes[row.key].initial = hidden

    def _private(self, rows):
        for row in rows:
            if row.trusted:
                continue
            node = self.nodes[row.key]
            if node.private_slot is None:
                node.private_slot = self.arena._allocate(1)[0]
            node.private_loops.add(row.loop)

    def _route(self, plans, rows, scratch, *, coda=False, gate=None):
        row_indices = {row.id: i for i, row in enumerate(rows)}
        writes, groups = [None] * len(rows), []
        for plan in plans:
            path = self._logical_path(plan)
            private = {
                (key, loop): self._timeline(loop, (self.nodes[key].private_slot,))[0]
                for key in plan.lineage for loop in self.nodes[key].private_loops
            } if gate is not None else {}
            views = coda_views(plan) if coda else core_views(plan, gate=gate, cached_draft=private)
            current = {}
            timeline = self.coda_timeline if coda else plan.phase
            for row in plan.rows:
                view = views.get(row.id)
                if view is None:
                    continue
                if view.write_private:
                    slot = private[row.key, row.loop]
                else:
                    logical = path[row.position] if view.write_prefix else scratch[row.id]
                    slot = self._timeline(timeline, (logical,))[0]
                writes[row_indices[row.id]] = current[row.id] = slot

            def prefix_slots(loop, extent):
                return self._timeline(self.coda_timeline if coda else loop, path[:extent])

            groups.extend(lower_cyclic_layer(plan, views, row_indices, prefix_slots=prefix_slots,
                                             scratch_slots=current, private_slots=private))
        if any(slot is None for slot in writes):
            raise ValueError("Cyclic route omitted a write")
        return IndexedLayer(tuple(writes), tuple(groups))

    def _native(self, rows, *, target_only):
        if not getattr(self.bridge, "cyclic_native_verifier", False):
            return {}
        return {"native_rows": tuple((i, row.key[0]) for i, row in enumerate(rows)
                                     if row.trusted and (not target_only or row.readout == "target"))}

    def _readout(self, plans, rows, hidden, scratch):
        indices = [i for i, row in enumerate(rows) if row.readout is not None]
        if not indices:
            return {}
        selected = tuple(rows[i] for i in indices)
        tokens, positions = [row.token for row in selected], [row.position for row in selected]
        layers = {}
        if self.huginn:
            route = self._route(plans, selected, scratch, coda=True)
            layers = {layer.layer_id: route for layer in self.layers["post"]}
        active = hidden if len(indices) == len(rows) else hidden.index_select(0, self.arena._indices(indices))
        options = self._native(selected, target_only=True) if self.huginn else {}
        logits = self.bridge.cyclic_role("post", tokens, positions, layers, active, **options).next_token_logits
        compare = self.arena._indices([row.compare_token if row.compare_token is not None else 0
                                       for row in selected])
        pred = logits.argmax(dim=-1, keepdim=True)
        gain = logits.gather(1, pred).float() - logits.gather(1, compare[:, None]).float()
        top = logits.topk(2, dim=-1).values.float()
        conf = top[:, :1] - top[:, 1:]
        fields = torch.cat((pred.int(), gain.view(torch.int32), conf.view(torch.int32)), dim=1).cpu()
        return {row.id: CyclicReadout(token, advantage if row.compare_token is not None else 0.0, confidence)
                for row, token, advantage, confidence in zip(
                    selected, fields[:, 0].tolist(), fields[:, 1].contiguous().view(torch.float32).tolist(),
                    fields[:, 2].contiguous().view(torch.float32).tolist(), strict=True)}

    def advance(self, plans):
        rows = tuple(row for plan in plans for row in plan.rows)
        if len(rows) > self.bridge.row_ids.numel():
            raise ValueError("Cyclic phase exceeds the SGLang row lease")
        self._birth(plans)
        if any(gate is not None for gate in self.gates):
            self._private(rows)
        starts = {row.id for plan in plans if plan.phase == 0 for row in plan.rows if row.trusted}
        states = [self.nodes[row.key] for row in rows]
        hidden = torch.stack([node.initial if row.fresh or row.id in starts else
                              node.trusted if row.trusted else node.spec
                              for row, node in zip(rows, states, strict=True)])
        injected = torch.stack([node.injected for node in states]) if self.huginn else None
        core_uses_scratch = None in self.gates
        scratch_rows = tuple(row for row in rows if (core_uses_scratch and not row.trusted)
                             or (self.huginn and row.readout == "draft"))
        free = self.arena._allocate(len(scratch_rows))
        try:
            scratch = dict(zip((row.id for row in scratch_rows), free, strict=True))
            routes = {gate: self._route(plans, rows, scratch, gate=gate) for gate in set(self.gates)}
            layers = {layer.layer_id: routes[gate]
                      for layer, gate in zip(self.layers["recurrent"], self.gates, strict=True)}
            core = self.bridge.cyclic_role("recurrent", [r.token for r in rows], [r.position for r in rows],
                                           layers, hidden, injected, **self._native(rows, target_only=False)).hidden
            for row, state, value in zip(rows, states, core, strict=True):
                if row.trusted:
                    state.trusted = value
                else:
                    state.spec = value
            return self._readout(plans, rows, core, scratch)
        finally:
            self.arena.free.extend(free)

    def retain(self, request, retention):
        prefix = self.arena.sequences[request].prefix
        for key in retention.verified:
            prefix.append(self._release(key).slot)
        for key in retention.discarded:
            self.arena.free.append(self._release(key).slot)

    def _release(self, key):
        node = self.nodes.pop(key)
        if node.private_slot is not None:
            self.arena.free.append(node.private_slot)
        return node

    def close(self):
        for node in self.nodes.values():
            self.arena.free.append(node.slot)
            if node.private_slot is not None:
                self.arena.free.append(node.private_slot)
        self.nodes.clear()


@torch.inference_mode()
def run_cyclic_sglang(executor, requests, *, draft_depth, width, interval, policy, margin, work_penalty,
                      draft_gates=(), max_rows=None, clock=perf_counter):
    """Run one fixed-admission greedy cohort; finished requests leave subsequent phases."""
    requests, draft_gates = tuple(requests), tuple(tuple(gate) for gate in draft_gates)
    n_layers = len(executor.model.attention_layers["recurrent"])
    if (not requests or executor.sequences or len({r.request_id for r in requests}) != len(requests)
            or any(r.arrival_tick or r.max_new_tokens < 1 for r in requests)
            or len(draft_gates) > n_layers or any(len(g) != 2 or min(g) < 0 for g in draft_gates)):
        raise ValueError("Expected an idle arena and fixed, unique cyclic requests and gates")
    schedulers = [LoopCacheCyclic(r, executor.depth, draft_depth, width=width, interval=interval,
                                  policy=policy, margin=margin, work_penalty=work_penalty) for r in requests]
    runner = _CyclicBatch(executor, draft_gates + (None,) * (n_layers - len(draft_gates)))
    if max_rows is not None and max_rows < 1:
        raise ValueError("The recurrent row limit must be positive")
    forwards = mixed = max_width = max_batched = 0
    results = {}
    steps = dict.fromkeys((r.request_id for r in requests), 0)
    cells = steps.copy()
    started = clock()
    arrived = {r.request_id: clock() for r in requests}

    def finish(scheduler):
        rid = scheduler.request.request_id
        now = clock()
        results[rid] = RequestResult(tuple(scheduler.output), scheduler.stop, steps[rid], cells[rid],
                                     first_at - arrived[rid], now - arrived[rid])
        executor.close(rid)

    try:
        first = executor.prefill(tuple(Prefill(r, executor.depth, ()) for r in requests))
        first_at = clock()
        if first.keys() != arrived.keys():
            raise ValueError("Executor returned the wrong cyclic prefill results")
        for scheduler in schedulers:
            request_id = scheduler.request.request_id
            scheduler.start(first[request_id].token)
            if scheduler.stop is not None:
                finish(scheduler)
        while active := [scheduler for scheduler in schedulers if scheduler.stop is None]:
            plans = tuple(scheduler.plan() for scheduler in active)
            width_now = sum(len(plan.rows) for plan in plans)
            if max_rows is not None and width_now > max_rows:
                raise ValueError("Cyclic phase exceeds the shared recurrent row limit")
            readouts = runner.advance(plans)
            forwards += 1
            mixed += len(plans) > 1
            max_width = max(max_width, width_now)
            max_batched = max(max_batched, len(plans))
            for scheduler, plan in zip(active, plans, strict=True):
                rid = scheduler.request.request_id
                steps[rid] += 1
                cells[rid] += len(plan.rows)
                retention = scheduler.step(plan, {r.id: readouts[r.id] for r in plan.rows if r.readout})
                runner.retain(rid, retention)
            for scheduler in active:
                if scheduler.stop is not None:
                    finish(scheduler)
    finally:
        runner.close()
        for request in requests:
            executor.close(request.request_id)
    return RunResult(results, clock() - started, forwards, mixed, max_width, max_batched)
