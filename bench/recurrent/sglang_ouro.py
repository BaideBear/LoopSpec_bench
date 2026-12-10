"""Ouro strategies on LoopSpec's native SGLang model, initially eager-only."""
from array import array

import torch

from .ouro import OuroExecutor, _Sequence, _prefill_readouts, _readout_batch
from .sglang_compat import DecodeRow, PackedRow, SGLangRecurrentDecode


class SGLangArena(OuroExecutor):
    """Map the reference planner's logical slots onto worker-leased SGLang slots."""

    def __init__(self, runner, depth, capacity, max_rows, make_state, *, timelines):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        self.model = runner.model
        if depth < 1 or capacity < 1 or max_rows < 1 or timelines < depth:
            raise ValueError("Depth and arena bounds must be positive")
        self.device = torch.device(runner.device)
        self.depth, self.capacity = depth, capacity
        self.free = list(range(capacity - 1, -1, -1))
        self.sequences = {}
        self._partial_prefills = {}
        self.make_state = make_state
        self.pass_timer = None
        self.audit = None

        options = SamplingParams(temperature=0, max_new_tokens=1)
        self._mapping_requests = [Req(f"shared-row-{i}", "", array("q"), options) for i in range(max_rows)]
        mapping_rows = runner.req_to_token_pool.alloc(self._mapping_requests)
        if mapping_rows is None:
            raise ValueError("SGLang request pool is too small for the worker's mapping lease")
        try:
            self.bridge = SGLangRecurrentDecode(runner, mapping_rows)
            requested = timelines * capacity
            allocator = runner.token_to_kv_pool_allocator
            physical = allocator.alloc(requested)
            if physical is None:
                raise ValueError(f"SGLang KV pool is too small: need {requested} slots, "
                                 f"have {allocator.available_size()} available")
            self._slot_ids = physical.tolist()
            if (getattr(runner, "compact_layer_slots", None) is not None
                    and any(slot != i for i, slot in enumerate(self._slot_ids, 1))):
                allocator.free(physical)
                raise ValueError("Compact KV requires the worker's initial contiguous lease")
        except BaseException:
            for request in self._mapping_requests:
                runner.req_to_token_pool.free(request)
            raise

    def _phys(self, logical_path):
        return tuple(self._slot_ids[slot] for slot in logical_path)

    def use_tensor_state_bank(self, enabled):
        if type(enabled) is not bool or self.sequences:
            raise ValueError('State storage can change only between completed arms')
        if enabled and getattr(self, 'frontier_state_cache_enabled', False):
            raise ValueError('Compare state storage mechanisms separately')
        if enabled and getattr(self, '_tensor_states', None) is None:
            from .sglang_state_bank import TensorStateBank
            self._tensor_states = TensorStateBank(self.capacity)
        self.tensor_state_bank_enabled = enabled

    def use_frontier_state_cache(self, enabled):
        if type(enabled) is not bool or self.sequences:
            raise ValueError('Frontier state reuse can change only between completed arms')
        if enabled and getattr(self, 'tensor_state_bank_enabled', False):
            raise ValueError('Compare state storage mechanisms separately')
        cache = getattr(self, '_frontier_states', None)
        if cache is not None:
            cache.clear()
        elif enabled:
            from .sglang_frontier_state import FrontierStateCache
            self._frontier_states = FrontierStateCache()
        self.frontier_state_cache_enabled = enabled

    def frontier_state_snapshot(self):
        from .sglang_frontier_state import FrontierStateCache
        cache = getattr(self, '_frontier_states', None)
        return dict(enabled=getattr(self, 'frontier_state_cache_enabled', False),
                    **(cache.work if cache else FrontierStateCache().work))

    def tensor_state_snapshot(self):
        bank = getattr(self, '_tensor_states', None)
        work = dict(bank.work) if bank else dict(hidden_rows_stored=0, hidden_rows_gathered=0,
                                               injected_rows_stored=0, injected_rows_gathered=0)
        return dict(enabled=getattr(self, 'tensor_state_bank_enabled', False),
                    allocated_bytes=bank.allocated_bytes if bank else 0, **work)

    def _physical_row(self, lane, route, physical_prefixes, *, timeline=None):
        # Scoped to one advance; retain() can extend the prefix afterwards.
        prefix, suffix = route
        timeline = lane.loop if timeline is None else timeline
        base = timeline * self.capacity
        key = lane.key[0], timeline
        physical = physical_prefixes.get(key)
        if physical is None:
            physical = physical_prefixes[key] = self._phys(base + slot for slot in prefix)
        path = physical + self._phys(base + slot for slot in suffix)
        return DecodeRow(lane.key[0], lane.token, lane.position, path)

    def _open_prompts(self, batch):
        if any(p.total_depth != self.depth for p in batch):
            raise ValueError("The runner requires the same target depth for all requests")
        prompts, prefixes = [], []
        for p in batch:
            request = p.request
            if request.request_id in self.sequences:
                raise ValueError("Request already owns a KV prefix")
            prefix = self._allocate(len(request.prompt))
            self.sequences[request.request_id] = _Sequence(prefix)
            prompts.append(request.prompt)
            prefixes.append(prefix)
        return prompts, prefixes

    def _open_chunks(self, chunks):
        prompts, prefixes = [], []
        for chunk in chunks:
            p, start, stop = chunk.prefill, chunk.start, chunk.stop
            request = p.request
            rid = request.request_id
            if not 0 <= start < stop <= len(request.prompt):
                raise ValueError("Invalid prefill chunk position")
            if not start:
                self._open_prompts((p,))
            elif self._partial_prefills.get(rid) != (p, start):
                raise ValueError("Prefill chunk must extend the preceding chunk for this request")
            if chunk.final:
                self._partial_prefills.pop(rid, None)
            else:
                self._partial_prefills[rid] = (p, stop)
            prompts.append(request.prompt[start:stop])
            prefixes.append(self.sequences[rid].prefix[:stop])
        return prompts, prefixes

    def _prompt(self, prompts, paths, timeline, offsets=None):
        base = timeline * self.capacity
        physical = [self._phys([base + slot for slot in path]) for path in paths]
        if offsets is None:
            return self.bridge.full_prompt(prompts, physical)
        return self.bridge._stage_extend([
            PackedRow(tokens, path[:i], path[i:])
            for tokens, path, i in zip(prompts, physical, offsets, strict=True)
        ])

    def _prefill_selected(self, logits, batch, indices):
        if len(indices) != len(batch):
            logits = logits.index_select(0, self._indices(indices))
        selected = [batch[i] for i in indices]
        audit = getattr(self, "audit", None)
        if audit is None:
            return _prefill_readouts(logits, selected)
        intervals = {}
        output = _prefill_readouts(logits, selected, intervals=intervals)
        ids = [item.request.request_id for item in selected]
        audit.record(ids, [self.sequences[rid].prefix for rid in ids], logits,
                     samples=[intervals.get(i) for i in range(len(ids))])
        return output

    def _audit_prompt_writes(self, prompts, prefixes):
        audit = getattr(self, "audit", None)
        if audit is not None:
            for prefix, prompt in zip(prefixes, prompts, strict=True):
                audit.write(prefix[-len(prompt):], prompt)

    def _audit_decode_writes(self, batch, states):
        audit = getattr(self, "audit", None)
        if audit is not None:
            audit.write([state.slot for state in states], [lane.token for lane in batch])

    def _readout_selected(self, logits, lanes, routes, selected):
        audit = getattr(self, "audit", None)
        if audit is None:
            return _readout_batch(logits, lanes, draft_top2=getattr(self, "draft_top2", None))
        intervals = {}
        output = _readout_batch(logits, lanes, intervals=intervals,
                                draft_top2=getattr(self, "draft_top2", None))
        final = [i for i, lane in enumerate(lanes) if lane.readout == "target"]
        if final:
            audit.record([lanes[i].key[0] for i in final],
                         [(*routes[selected[i]][0], *routes[selected[i]][1]) for i in final],
                         logits.index_select(0, self._indices(final)),
                         samples=[intervals.get(i) for i in final])
        return output

    def close(self, request_id):
        cache = getattr(self, '_frontier_states', None)
        if cache is not None:
            cache.clear()
        partial = getattr(self, "_partial_prefills", None)
        if partial is not None:
            partial.pop(request_id, None)
        super().close(request_id)


class SGLangOuroExecutor(SGLangArena):
    """Ouro uses attention-free prelude and readout."""

    def __init__(self, runner, depth, capacity, max_rows, make_state):
        model = runner.model
        if model.spec.family != "ouro" or any(model.attention_layers[r] for r in ("pre", "post")):
            raise ValueError("Expected LoopSpec's Ouro model with attention-free pre and post")
        super().__init__(runner, depth, capacity, max_rows, make_state, timelines=depth)

    @torch.inference_mode()
    def prefill(self, batch):
        prompts, prefixes = self._open_prompts(batch)
        return self._prefill_prompt_rows(batch, prompts, prefixes, None, list(range(len(batch))))

    @torch.inference_mode()
    def prefill_chunks(self, chunks):
        prompts, prefixes = self._open_chunks(chunks)
        return self._prefill_prompt_rows([c.prefill for c in chunks], prompts, prefixes,
                                         [c.start for c in chunks], [i for i, c in enumerate(chunks) if c.final])

    def _prefill_prompt_rows(self, batch, prompts, prefixes, offsets, selected):
        self._audit_prompt_writes(prompts, prefixes)
        hidden = None
        for stage in range(self.depth):
            native = self._prompt(prompts, prefixes, stage, offsets)
            if hidden is None:
                hidden = self.model.pre_executor.embed_tokens(native.input_ids)
            state = self.bridge.core_prefill(native, hidden)
            hidden = state.hidden
        return self._prefill_selected(self.bridge.readout(state, native), batch, selected) if selected else {}

    @torch.inference_mode()
    def advance(self, batch):
        states, routes = self._decode_routes(batch)
        self._audit_decode_writes(batch, states)
        timer = self.pass_timer
        if timer is not None:
            timer.begin()
        bank = self._tensor_states if getattr(self, 'tensor_state_bank_enabled', False) else None
        cache = self._frontier_states if getattr(self, 'frontier_state_cache_enabled', False) else None
        reused = cache.take(states) if cache is not None else None
        slots = self._indices([state.slot for state in states]) if bank is not None else None
        new = [] if reused is not None else [i for i, state in enumerate(states)
            if (state.completed == 0 if bank is not None else state.hidden is None)]
        if new:
            embeddings = self.model.pre_executor.embed_tokens(self._indices([batch[i].token for i in new]))
            if bank is not None:
                bank.write('hidden', self._indices([states[i].slot for i in new]), embeddings)
            else:
                for i, embedding in zip(new, embeddings, strict=True):
                    states[i].hidden = embedding
        hidden = (reused[0] if reused is not None else bank.gather('hidden', slots)
                  if bank is not None else torch.stack([state.hidden for state in states]))
        physical_prefixes = {}
        rows = [self._physical_row(lane, route, physical_prefixes)
                for lane, route in zip(batch, routes, strict=True)]
        result = self.bridge.core_lanes(batch, rows, hidden)
        if bank is not None:
            bank.write('hidden', slots, result.hidden)
        if cache is not None:
            cache.store(states, result.hidden)
        for state, row in zip(states, [None]*len(states) if bank is not None or cache is not None else result.hidden, strict=True):
            if bank is None and cache is None:
                state.hidden = row
            state.completed += 1

        readout_rows = [i for i, lane in enumerate(batch) if lane.readout is not None]
        gate = getattr(self, "draft_readout_gate", None)
        deferred = {}
        if gate is not None:
            readout_rows, deferred = gate(result.hidden, batch, readout_rows)
        if not readout_rows:
            if timer is not None:
                timer.end()
            return deferred
        lanes = [batch[i] for i in readout_rows]
        post = self.bridge.post_only([lane.token for lane in lanes], [lane.position for lane in lanes])
        state = self.make_state(hidden=result.hidden.index_select(0, self._indices(readout_rows)),
                                positions=post.positions)
        logits = self.bridge.readout(state, post)
        if timer is not None:
            timer.end()
        output = self._readout_selected(logits, lanes, routes, readout_rows)
        output.update(deferred)
        return output


def load_recurrent_runner(path, slots, max_rows, *, dtype, seed=0, context=2048, deterministic=False,
                          mem_fraction_static=None, compact_huginn_layout=None, unified_decode=False,
                          native_packloop=False):
    """Initialize a dedicated, single-GPU LoopSpec ModelRunner without HTTP."""
    if unified_decode and not deterministic:
        raise ValueError("Unified decode requires batch-invariant SGLang operators")
    if native_packloop and (not deterministic or unified_decode):
        raise ValueError("Native PackLoop requires deterministic, unmodified DECODE")
    from sglang import bench_one_batch
    from sglang.srt.server_args import PortArgs, ServerArgs
    from sglang_recurrent.integrations.sglang import install_sglang_config_compatibility, register_recurrent_models
    from sglang_recurrent.modeling.contracts import RecurrentState
    from sglang_recurrent.server.loopspec_runner import _install_eager_recurrent_state_bridge

    parser = install_sglang_config_compatibility("RecurrentServingModel")
    register_recurrent_models()
    args = ServerArgs(
        model_path=str(path), tokenizer_path=str(path), model_config_parser=parser,
        trust_remote_code=True, dtype=dtype, model_impl="sglang",
        attention_backend="triton", page_size=1, context_length=context,
        enable_deterministic_inference=deterministic,
        disable_cuda_graph=True, disable_overlap_schedule=True, disable_radix_cache=True, chunked_prefill_size=-1,
        max_running_requests=max_rows, max_total_tokens=max(4096, slots), random_seed=seed,
        mem_fraction_static=mem_fraction_static,
    )
    ports = PortArgs.init_new(args)
    if compact_huginn_layout is None:
        loaded, _ = bench_one_batch.load_model(args, ports, gpu_id=0, tp_rank=0)
        runner = loaded.torch_runner
    else:
        from .sglang_compact_kv import load_compact_huginn_runner

        runner = load_compact_huginn_runner(args, ports, compact_huginn_layout)
    _install_eager_recurrent_state_bridge(runner)
    if unified_decode:
        from .sglang_unified_decode import install_unified_decode

        install_unified_decode(runner, max_rows)
    if native_packloop:
        from .sglang_native_packloop import install_native_packloop

        install_native_packloop(runner)
    return runner, RecurrentState


def load_sglang_ouro(path, depth, capacity, max_rows, *, deterministic=False, mem_fraction_static=None,
                     unified_decode=False, native_packloop=False, seed=0, context=2048):
    runner, make_state = load_recurrent_runner(path, depth * capacity, max_rows,
                                               dtype="float16", deterministic=deterministic,
                                               mem_fraction_static=mem_fraction_static,
                                               unified_decode=unified_decode, native_packloop=native_packloop,
                                               seed=seed, context=context)
    return SGLangOuroExecutor(runner, depth, capacity, max_rows, make_state)
