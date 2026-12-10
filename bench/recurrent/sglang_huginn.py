"""Huginn P/R/C on the shared SGLang arena with per-request coda routing."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch

from bench.common import read_json
from bench.huginn_state import state_bank

from .logit_audit import TargetLogitAudit as TargetLogitAudit
from .ouro import _Sequence
from .sglang_compact_kv import HuginnKVLayout
from .sglang_ouro import SGLangArena, load_recurrent_runner


def verify_huginn_backend(root, *, loopspec_commit, copyloop_commit):
    root = Path(root).resolve()
    path = root / "benchmark_backend_manifest.json"
    manifest = read_json(path)
    actual = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (root / "sglang_recurrent").rglob("*.py") if p.resolve().is_relative_to(root)}
    if (manifest["method"] != "loopspec" or manifest["upstream_commit"] != loopspec_commit
            or manifest["huginn_layers_from_copyloop_commit"] != copyloop_commit
            or manifest["initial_state"] != "position_bank_fp32_truncated_then_cast"
            or not actual or actual != manifest["files_sha256"]):
        raise ValueError("Huginn backend differs from the pinned prepared LoopSpec backport")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(slots=True)
class _PromptLease:
    slots: tuple[int, ...]
    readers: int


class SGLangHuginnExecutor(SGLangArena):
    prelude_timeline = 0

    def use_quiet_execution(self, mode):
        if mode not in (None, 'serial', 'metadata', 'graph') or self.sequences:
            raise ValueError('Quiet execution can change only between completed arms')
        if mode is not None and (
                self.audit is not None or self.pass_timer is not None
                or getattr(self, 'tensor_state_bank_enabled', False)
                or getattr(self, 'frontier_state_cache_enabled', False)
                or not hasattr(self.bridge, 'core_quiet')
                or len(self._slot_ids) != self.depth*self.capacity
                or any(slot != i+1 for i, slot in enumerate(self._slot_ids))):
            raise ValueError('Quiet execution requires a contiguous lease and ordinary unaudited tensor storage')
        if mode == 'graph' and not hasattr(self.bridge, 'core_segment_graphs'):
            from .sglang_core_graph import CoreSegmentGraphs

            self.bridge.core_segment_graphs = CoreSegmentGraphs(self.bridge)
        self.quiet_execution_mode = mode
        if not hasattr(self, 'quiet_execution_work'):
            self.quiet_execution_work = dict(windows=0, core_forwards=0, core_rows=0,
                                            metadata_stages=0, mapping_shifts=0)

    def quiet_execution_snapshot(self):
        return dict(mode=getattr(self, 'quiet_execution_mode', None),
                    **getattr(self, 'quiet_execution_work', dict(windows=0, core_forwards=0,
                        core_rows=0, metadata_stages=0, mapping_shifts=0)))

    def atomic_quiet_horizon(self, batch, limit):
        """Interior atomic cores may reuse state, but never skip a coda write."""
        if not batch or any(lane.readout is not None or lane.sample is not None
                            or lane.iterations != 1 or lane.pack or lane.tree_pack for lane in batch):
            return 1
        for lane in batch:
            checkpoint = min(d for d in (*self.request_coda_groups[lane.key[0]], self.depth)
                             if d > lane.loop)
            limit = min(limit, checkpoint - lane.loop - 1)
        return max(1, limit)

    @torch.inference_mode()
    def advance_quiet(self, batch, iterations):
        mode = getattr(self, 'quiet_execution_mode', None)
        if (mode not in ('serial', 'metadata', 'graph') or type(iterations) is not int or iterations < 2
                or not batch or self.audit is not None or self.pass_timer is not None
                or getattr(self, 'tensor_state_bank_enabled', False)
                or getattr(self, 'frontier_state_cache_enabled', False)
                or any(lane.readout is not None or lane.sample is not None or lane.iterations != 1
                       or lane.pack or lane.tree_pack or lane.loop < 0 or lane.loop+iterations >= self.depth
                       or any(lane.loop < d <= lane.loop+iterations for d in self.request_coda_groups[lane.key[0]])
                       for lane in batch)):
            raise ValueError('Quiet executor must stop before every physical coda checkpoint')
        states, routes = self._decode_routes(batch)
        planned = {lane.key for lane in batch}
        for lane, state in zip(batch, states, strict=True):
            sequence = self.sequences[lane.key[0]]
            parent = state.parent
            while parent != sequence.last_verified:
                ancestor = sequence.nodes[parent]
                if parent not in planned and ancestor.completed < lane.loop+iterations:
                    raise ValueError('Quiet window would overtake a paused causal ancestor')
                parent = ancestor.parent
        physical_prefixes = {}
        new = [i for i, state in enumerate(states) if state.hidden is None]
        if new:
            pre = self.bridge.prelude(rows=[self._physical_row(batch[i], routes[i], physical_prefixes,
                                            timeline=self.prelude_timeline) for i in new])
            for i, hidden, injected in zip(new, pre.hidden, pre.injected, strict=True):
                states[i].hidden, states[i].injected = hidden, injected
        hidden = torch.stack([state.hidden for state in states])
        injected = torch.stack([state.injected for state in states])
        rows = [self._physical_row(lane, route, physical_prefixes) for lane, route in zip(batch, routes, strict=True)]
        if mode == 'graph':
            result = self.bridge.core_segment_graphs.run(rows, hidden, injected, iterations, self.capacity)
        else:
            result = self.bridge.core_quiet(rows, hidden, injected, iterations, self.capacity,
                                           reuse_metadata=mode == 'metadata')
        for state, hidden in zip(states, result.hidden, strict=True):
            state.hidden = hidden
            state.completed += iterations
        work = self.quiet_execution_work
        work['windows'] += 1
        work['core_forwards'] += iterations
        work['core_rows'] += len(batch)*iterations
        work['metadata_stages'] += 1 if mode in ('metadata', 'graph') else iterations
        work['mapping_shifts'] += iterations-1 if mode in ('metadata', 'graph') else 0
        return {}

    def __init__(self, runner, depth, capacity, max_rows, make_state, coda_depths, context, seed, *,
                 share_prompt_kv=False):
        model = runner.model
        if (model.spec.block_layout != "huginn_sandwich"
                or not all(model.attention_layers.values())):
            raise ValueError("Expected the Huginn sandwich model with attention in every role")
        layer_ids = [layer.layer_id for layers in model.attention_layers.values() for layer in layers]
        if len(layer_ids) != len(set(layer_ids)):
            raise ValueError("Huginn KV timelines require disjoint physical layers for each role")
        layout = HuginnKVLayout(depth, capacity, tuple(coda_depths))
        # Slot IDs address each physical layer independently. Alternate codas
        # must be distinct from one another, but can reuse recurrent addresses.
        super().__init__(runner, depth, capacity, max_rows, make_state, timelines=depth)
        self.coda_group = layout.coda_group
        self.request_coda_groups = {}
        self.selective_logits = False
        self.readout_work = dict(coda_rows=0, vocabulary_rows=0, requested_rows=0)
        self._prompt_leases = {} if share_prompt_kv else None
        self.reused_prompt_requests = 0 if share_prompt_kv else None
        parameter = next(model.parameters())
        pre = model.pre_executor
        # Match the archived HF AR's initial state without making it depend on
        # lane order, rejections, concurrent admissions or warmup calls.
        pre._bench_state_bank = state_bank(context, model.config.hidden_size, pre.init_std,
                                           pre.embed_scale, seed, self.device, parameter.dtype)

    @torch.inference_mode()
    def prefill(self, batch):
        leases = getattr(self, "_prompt_leases", None)
        if leases is None:
            return self._prefill_batch(batch)
        if self.audit is not None or any(p.request.sampling is not None for p in batch):
            raise ValueError("Shared prompt KV requires greedy requests and no logit audit")
        ids = [p.request.request_id for p in batch]
        if len(set(ids)) != len(ids) or self.sequences.keys() & set(ids):
            raise ValueError("Shared prompt KV requires distinct, unopened requests")
        groups = {}
        for p in batch:
            key = (p.request.prompt, p.total_depth, p.draft_depths, p.share_readout_cache)
            groups.setdefault(key, []).append(p)
        first = self._prefill_batch(tuple(group[0] for group in groups.values()))
        for group in groups.values():
            if len(group) == 1:
                continue
            owner = group[0].request.request_id
            lease = _PromptLease(tuple(self.sequences[owner].prefix), len(group))
            leases[owner] = lease
            for item in group[1:]:
                rid = item.request.request_id
                self.sequences[rid] = _Sequence(list(lease.slots))
                self.request_coda_groups[rid] = self.request_coda_groups[owner].copy()
                leases[rid] = lease
                first[rid] = first[owner]
            self.reused_prompt_requests += len(group) - 1
        return first

    def _prefill_batch(self, batch):
        prompts, prefixes = self._open_prompts(batch)
        return self._prefill_prompt_rows(batch, prompts, prefixes, None, list(range(len(batch))))

    @torch.inference_mode()
    def prefill_chunks(self, chunks):
        if getattr(self, "_prompt_leases", None) is not None:
            raise ValueError("Chunked prefill cannot reuse prompt KV")
        prompts, prefixes = self._open_chunks(chunks)
        return self._prefill_prompt_rows([c.prefill for c in chunks], prompts, prefixes,
                                         [c.start for c in chunks], [i for i, c in enumerate(chunks) if c.final])

    def _prefill_prompt_rows(self, batch, prompts, prefixes, offsets, finalized):
        self._audit_prompt_writes(prompts, prefixes)
        buckets = {}
        for i, p in enumerate(batch):
            depths = (*p.draft_depths, self.depth)
            stored = set(p.stored_readout_depths)
            if not stored <= self.coda_group.keys() or any(not 1 <= d <= self.depth for d in depths):
                raise ValueError("Request uses an undeclared coda depth")
            self.request_coda_groups[p.request.request_id] = {
                d: self.coda_group[self.depth if p.share_readout_cache else d] for d in depths
            }
            for depth in stored:
                buckets.setdefault(depth, []).append(i)

        pre = self.bridge.prelude(batch=self._prompt(prompts, prefixes, self.prelude_timeline, offsets))
        hidden, injected = pre.hidden, pre.injected
        starts = [0]
        for prompt in prompts:
            starts.append(starts[-1] + len(prompt))
        for stage in range(self.depth):
            core = self._prompt(prompts, prefixes, stage, offsets)
            hidden = self.bridge.core_prefill(core, hidden, injected).hidden
            depth = stage + 1
            if depth in buckets:
                selected = buckets[depth]
                post = self._prompt([prompts[i] for i in selected], [prefixes[i] for i in selected],
                                    self.coda_group[depth], [offsets[i] for i in selected] if offsets is not None else None)
                active = hidden if len(selected) == len(batch) else torch.cat(
                    [hidden[starts[i]:starts[i + 1]] for i in selected]
                )
                logits = self.bridge.coda(active, batch=post)
        if not finalized:
            return {}
        return self._prefill_selected(logits, batch, finalized)

    @torch.inference_mode()
    def advance(self, batch):
        states, routes = self._decode_routes(batch)
        self._audit_decode_writes(batch, states)
        timer = self.pass_timer
        if timer is not None:
            timer.begin()
        physical_prefixes = {}
        bank = self._tensor_states if getattr(self, 'tensor_state_bank_enabled', False) else None
        cache = self._frontier_states if getattr(self, 'frontier_state_cache_enabled', False) else None
        reused = cache.take(states) if cache is not None else None
        slots = self._indices([state.slot for state in states]) if bank is not None else None
        new = [] if reused is not None else [i for i, state in enumerate(states)
            if (state.completed == 0 if bank is not None else state.hidden is None)]
        if new:
            pre = self.bridge.prelude(rows=[
                self._physical_row(batch[i], routes[i], physical_prefixes, timeline=self.prelude_timeline)
                for i in new
            ])
            if bank is not None:
                new_slots = self._indices([states[i].slot for i in new])
                bank.write('hidden', new_slots, pre.hidden)
                bank.write('injected', new_slots, pre.injected)
            else:
                for i, hidden, injected in zip(new, pre.hidden, pre.injected, strict=True):
                    states[i].hidden, states[i].injected = hidden, injected
        if reused is not None:
            hidden, injected = reused
        elif bank is not None:
            hidden, injected = bank.gather('hidden', slots), bank.gather('injected', slots)
        else:
            hidden, injected = torch.stack([state.hidden for state in states]), torch.stack([state.injected for state in states])
        core = self.bridge.core_lanes(
            batch, [self._physical_row(lane, route, physical_prefixes) for lane, route in
                    zip(batch, routes, strict=True)],
            hidden, injected,
        )
        if bank is not None:
            bank.write('hidden', slots, core.hidden)
        if cache is not None:
            cache.store(states, core.hidden, injected)
        coda_rows, coda_indices, readout_indices = [], [], []
        for i, (lane, state, hidden) in enumerate(zip(batch, states,
                [None]*len(states) if bank is not None or cache is not None else core.hidden, strict=True)):
            if bank is None and cache is None:
                state.hidden = hidden
            state.completed += 1
            timeline = self.request_coda_groups[lane.key[0]].get(state.completed)
            if timeline is not None:
                # M1's due lanes form a causal prefix of its frontier. Their
                # writes replace the old coda values before any coda read.
                # Other policies keep a cache per depth, including ancestor
                # writes at that depth even when no logits were requested.
                if lane.readout is not None:
                    readout_indices.append(len(coda_indices))
                coda_indices.append(i)
                coda_rows.append(self._physical_row(lane, routes[i], physical_prefixes, timeline=timeline))
            elif lane.readout is not None:
                raise ValueError("Readout is missing its coda timeline")
        if not coda_indices:
            if timer is not None:
                timer.end()
            return {}
        hidden = core.hidden if len(coda_indices) == len(batch) else core.hidden.index_select(0, self._indices(coda_indices))
        selective = getattr(self, 'selective_logits', False)
        if selective:
            logits = self.bridge.coda(hidden, rows=coda_rows, logit_indices=readout_indices)
            if ((not readout_indices and logits is not None)
                    or (readout_indices and (logits is None or len(logits) != len(readout_indices)))):
                raise RuntimeError('Native selected logits do not match requested decode rows')
        else:
            logits = self.bridge.coda(hidden, rows=coda_rows)
        work = getattr(self, 'readout_work', None)
        if work is not None:
            work['coda_rows'] += len(coda_indices)
            work['vocabulary_rows'] += len(readout_indices) if selective else len(coda_indices)
            work['requested_rows'] += len(readout_indices)
        if timer is not None:
            timer.end()
        if not readout_indices:
            return {}
        if not selective and len(readout_indices) != len(coda_indices):
            logits = logits.index_select(0, self._indices(readout_indices))
        selected = [coda_indices[i] for i in readout_indices]
        return self._readout_selected(logits, [batch[i] for i in selected], routes, selected)

    def close(self, request_id):
        leases = getattr(self, "_prompt_leases", None)
        lease = leases.pop(request_id, None) if leases is not None else None
        if lease is not None:
            # Only the last reader returns the immutable prompt slots. Each
            # reader still releases its own generated suffix in close().
            seq = self.sequences[request_id]
            del seq.prefix[:len(lease.slots)]
            lease.readers -= 1
            if not lease.readers:
                self.free.extend(lease.slots)
        super().close(request_id)
        self.request_coda_groups.pop(request_id, None)


def load_sglang_huginn(path, depth, capacity, max_rows, *, coda_depths, context, seed, deterministic=False,
                       mem_fraction_static=None, compact_kv=False, share_prompt_kv=False, unified_decode=False,
                       native_packloop=False):
    if share_prompt_kv and not deterministic:
        raise ValueError("Shared prompt KV requires deterministic Huginn operators")
    layout = HuginnKVLayout(depth, capacity, tuple(coda_depths))
    runner, make_state = load_recurrent_runner(
        path, layout.slots, max_rows, dtype="bfloat16", context=context, seed=seed,
        deterministic=deterministic, mem_fraction_static=mem_fraction_static,
        compact_huginn_layout=layout if compact_kv else None,
        unified_decode=unified_decode, native_packloop=native_packloop,
    )
    return SGLangHuginnExecutor(runner, depth, capacity, max_rows, make_state, layout.coda_depths, context, seed,
                               share_prompt_kv=share_prompt_kv)
