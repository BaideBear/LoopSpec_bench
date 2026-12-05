"""Experimental exact-width recurrent segments on the existing leased KV arena.

This module contains no candidate generation or request scheduling. The caller
must prove the same quiet-window contract as the eager bridge. Graph outputs
are cloned before returning so subsequent replays cannot mutate live states.
"""
from copy import copy
from types import SimpleNamespace

import torch


class CoreSegmentGraphs:
    def __init__(self, bridge, *, max_entries=16, replay_span="segment"):
        runner = bridge.runner
        backend = runner.attn_backend
        if (runner.model.spec.block_layout != "huginn_sandwich"
                or runner.decode_cuda_graph_runner is not None
                or type(backend).__name__ != "TritonAttnBackend"
                or hasattr(backend, "unified_decode")
                or backend.use_mla or backend.use_sliding_window_kv_pool
                or (backend.sliding_window_size or -1) > 0
                or type(max_entries) is not int or max_entries < 1
                or replay_span not in ("segment", "single", "affine")):
            raise ValueError("Core segment graphs require ordinary eager Huginn Triton attention")
        self.bridge = bridge
        self.entries = {}
        self.max_entries = max_entries
        self.replay_span = replay_span
        if replay_span == "affine":
            owner = getattr(backend, "_bench_affine_graph_owner", None)
            if owner is None:
                # Attention scratch has one owner, outside private graph pools.
                # All calls on a bridge are serialized on one CUDA stream.
                backend.init_cuda_graph_state(bridge.row_ids.numel(), bridge.row_ids.numel())
                backend._bench_affine_graph_owner = bridge
            elif owner is not bridge:
                raise ValueError("Affine graph scratch belongs to another bridge")
        self.work = dict(captures=0, replays=0, core_rows=0, core_forwards=0,
                         capacity_fallbacks=0, fallback_core_rows=0,
                         capture_warmup_forwards=0, capture_warmup_rows=0,
                         output_clones=0)

    @torch.inference_mode()
    def run(self, rows, hidden, injected, iterations, stride):
        self.bridge.validate_quiet(rows, hidden, injected, iterations, stride, True)
        if hidden.device.type != "cuda" or injected is None:
            raise ValueError("Huginn segment graphs require CUDA hidden and injected state")
        # _stage validates ownership, causal reads, mapping capacity and writes.
        captured_steps = iterations if self.replay_span == "segment" else 1
        key = (len(rows), captured_steps, stride, tuple(hidden.shape), hidden.dtype)
        entry = self.entries.get(key)
        if entry is None:
            if len(self.entries) >= self.max_entries:
                self.work["capacity_fallbacks"] += 1
                self.work["fallback_core_rows"] += len(rows) * iterations
                return self.bridge.core_quiet(rows, hidden, injected, iterations,
                                              stride, reuse_metadata=True)
            batch = self.bridge._stage(rows)
            factory = {"segment": _Segment, "single": _RollingSegment,
                       "affine": _AffineSegment}[self.replay_span]
            entry = factory(self.bridge, batch, hidden, injected, captured_steps, stride)
            self.entries[key] = entry
            self.work["captures"] += 1
            self.work["capture_warmup_forwards"] += 2 * captured_steps
            self.work["capture_warmup_rows"] += 2 * len(rows) * captured_steps
            batch = self.bridge._stage(rows)  # Warmup wrote later loop timelines.
        else:
            batch = self.bridge._stage(rows)
        entry.upload(batch, hidden, injected)
        replay_count = 1 if self.replay_span == "segment" else iterations
        for _ in range(replay_count):
            entry.graph.replay()
        self.work["replays"] += replay_count
        self.work["core_rows"] += len(rows) * iterations
        self.work["core_forwards"] += iterations
        self.work["output_clones"] += 1
        # State nodes can outlive the next same-width replay. Never hand their
        # owners a view into graph-owned output storage.
        return SimpleNamespace(hidden=entry.output.hidden.clone())


class _Segment:
    def __init__(self, bridge, batch, hidden, injected, iterations, stride):
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        self.bridge = bridge
        self.batch = copy(batch)
        self.iterations, self.stride = iterations, stride
        self.hidden = torch.empty_like(hidden)
        self.injected = torch.empty_like(injected)
        self.batch.hidden_states = self.hidden
        self.batch.injected = self.injected
        self.batch.recurrent_role = "recurrent"
        for name in ("input_ids", "req_pool_indices", "seq_lens", "orig_seq_lens",
                     "out_cache_loc", "positions"):
            setattr(self.batch, name, getattr(batch, name).clone())
        # Native attention supports an upper-bound KV-index allocation when
        # this is None. Context lengths remain device inputs, not cache keys.
        self.batch.seq_lens_sum = None
        self.width = bridge.mapping.shape[1]
        self.paths = torch.empty((len(hidden), self.width), device=hidden.device,
                                 dtype=bridge.mapping.dtype)
        self.upload(batch, hidden, injected)
        initial_paths = self.paths.clone()
        side = torch.cuda.Stream(device=hidden.device)
        side.wait_stream(torch.cuda.current_stream(hidden.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._execute(forward_context, ForwardContext)
        torch.cuda.current_stream(hidden.device).wait_stream(side)
        torch.cuda.synchronize(hidden.device)
        self.upload(batch, hidden, injected, paths=False)
        self.paths.copy_(initial_paths)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = self._execute(forward_context, ForwardContext)

    def upload(self, batch, hidden, injected, *, paths=True):
        self.hidden.copy_(hidden)
        self.injected.copy_(injected)
        for name in ("input_ids", "req_pool_indices", "seq_lens", "orig_seq_lens",
                     "out_cache_loc", "positions"):
            getattr(self.batch, name).copy_(getattr(batch, name))
        if paths:
            self.paths.copy_(self.bridge.mapping[batch.req_pool_indices, :self.width])

    def _execute(self, forward_context, context_type):
        bridge, batch = self.bridge, self.batch
        hidden = self.hidden
        increments = self.paths.ne(0).to(self.paths.dtype) * self.stride
        paths = self.paths
        initial_writes = batch.out_cache_loc.clone()
        with forward_context(context_type(attn_backend=bridge.runner.attn_backend)):
            for offset in range(self.iterations):
                if offset:
                    paths = paths + increments
                bridge.mapping[batch.req_pool_indices, :self.width] = paths
                current = copy(batch)
                current.hidden_states = hidden
                current.out_cache_loc = initial_writes + offset * self.stride
                # Capture the native metadata kernels too; no single-request
                # allocator, graph runner, prefix overlay or custom attention.
                bridge.runner.attn_backend.init_forward_metadata(current)
                result = bridge.runner.model(current.input_ids, current.positions, current)
                hidden = result.hidden.contiguous()
        return result


class _RollingSegment(_Segment):
    def _execute(self, forward_context, context_type):
        result = super()._execute(forward_context, context_type)
        # These updates are inside the one-step graph. Replaying it advances
        # exactly one physical recurrent timeline, with no host metadata edit.
        self.paths.add_(self.paths.ne(0).to(self.paths.dtype) * self.stride)
        self.batch.out_cache_loc.add_(self.stride)
        self.hidden.copy_(result.hidden)
        return result


class _AffineSegment:
    """Reuse an indexed attention frontier while only its physical depth shifts."""

    def __init__(self, bridge, batch, hidden, injected, iterations, stride):
        if iterations != 1:
            raise ValueError("An affine graph advances one recurrent depth per replay")
        self.bridge, self.stride = bridge, stride
        self.batch = copy(batch)
        self.hidden, self.injected = torch.empty_like(hidden), torch.empty_like(injected)
        self.batch.hidden_states, self.batch.injected = self.hidden, self.injected
        self.batch.recurrent_role = "recurrent"
        for name in ("input_ids", "req_pool_indices", "seq_lens", "orig_seq_lens",
                     "out_cache_loc", "positions"):
            setattr(self.batch, name, getattr(batch, name).clone())
        self.upload(batch, hidden, injected)
        side = torch.cuda.Stream(device=hidden.device)
        side.wait_stream(torch.cuda.current_stream(hidden.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._execute()
        torch.cuda.current_stream(hidden.device).wait_stream(side)
        self.upload(batch, hidden, injected)
        torch.cuda.synchronize(hidden.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = self._execute()

    def upload(self, batch, hidden, injected):
        self.hidden.copy_(hidden)
        self.injected.copy_(injected)
        for name in ("input_ids", "req_pool_indices", "seq_lens", "orig_seq_lens",
                     "out_cache_loc", "positions"):
            getattr(self.batch, name).copy_(getattr(batch, name))
        # Dynamic request/branch identities and ragged lengths enter here.
        # Native SGLang builds indptr/indices/splits once for the quiet window.
        self.bridge.runner.attn_backend.init_forward_metadata_out_graph(self.batch, in_capture=True)

    def _execute(self):
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        runner, batch = self.bridge.runner, self.batch
        with forward_context(ForwardContext(attn_backend=runner.attn_backend)):
            result = runner.model(batch.input_ids, batch.positions, batch)
        # Every visible address belongs to the caller-proven contiguous depth
        # lease. Sequence lengths and positions stay fixed inside this window.
        # Only the prefix addressed by kv_indptr is consumed by attention.
        indices = runner.attn_backend.cuda_graph_kv_indices
        indices[:batch.batch_size * runner.attn_backend.max_context_len].add_(self.stride)
        batch.out_cache_loc.add_(self.stride)
        self.hidden.copy_(result.hidden)
        return result
