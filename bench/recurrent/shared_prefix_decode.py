"""Optional DECODE KV-load reuse; never aliases or removes a query's KV tail."""
from collections import defaultdict
from contextlib import contextmanager


def split_stride(length):
    splits = (length + 255) // 256
    return ((length + splits * 32 - 1) // (splits * 32)) * 32


def pair_plan(rows):
    """Pair same-request queries with equal native split geometry and >=64 common slots.

    Query indices remain in the original forward order. The common prefix is
    checked using physical slots, including every position, not token equality.
    The original mapping and native per-query split counts remain authoritative.
    """
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        path = row.kv_path
        if not row.request_id or len(path) != row.position + 1 or not path:
            raise ValueError("Invalid shared-prefix query")
        buckets[(row.request_id, split_stride(len(path)))].append(i)
    pairs, saved = [], 0
    for (_, stride), indices in buckets.items():
        indices.sort(key=lambda i: rows[i].kv_path)
        pos = 0
        while pos < len(indices):
            first = indices[pos]
            second = indices[pos + 1] if pos + 1 < len(indices) else -1
            common = 0
            if second >= 0:
                for a, b in zip(rows[first].kv_path, rows[second].kv_path):
                    if a != b:
                        break
                    common += 1
            if common >= 64:
                pairs.append((first, second, common, stride))
                saved += common
                pos += 2
            else:
                pairs.append((first, -1, 0, stride))
                pos += 1
    if not saved:
        return None
    return pairs


class SharedPrefixDecode:
    def __init__(self, backend, launch):
        self.backend, self.launch = backend, launch
        self.native = backend.forward_decode
        self.calls = self.pairs = self.shared_positions = 0
        self.active, self.in_scope = None, False

    @contextmanager
    def scope(self, plan, expected_calls):
        if self.in_scope:
            raise ValueError("Prefix attention scopes cannot nest")
        before = self.calls
        self.active, self.in_scope = plan, True
        try:
            yield
            if plan is not None and self.calls - before != expected_calls:
                raise ValueError("Prefix kernel did not run for every planned attention layer")
        finally:
            self.active, self.in_scope = None, False

    def prepare(self, rows, upload):
        plan = pair_plan(rows)
        if plan is None:
            return None
        import torch
        self.pairs += sum(b >= 0 for _, b, _, _ in plan)
        self.shared_positions += sum(n for _, _, n, _ in plan)
        return upload(plan, torch.int32)

    def forward(self, q, k, v, layer, batch, save_kv_cache=True, sinks=None):
        # SGLang EagerRunner reconstructs ForwardBatch and drops undeclared
        # fields. The bridge's serialized forward owns this explicit scope.
        plan = self.active
        if plan is None:
            return self.native(q, k, v, layer, batch, save_kv_cache, sinks)
        import torch
        if (not batch.forward_mode.is_decode() or sinks is not None
                or layer.is_cross_attention or layer.logit_cap != 0
                or (layer.sliding_window_size or 0) > 0 or layer.xai_temperature_len > 0
                or layer.k_scale is not None or layer.v_scale is not None):
            raise ValueError("Prefix-load reuse requires unquantized full MHA DECODE")
        pool, metadata = self.backend.token_to_kv_pool, self.backend.forward_metadata
        keys, values = pool.get_kv_buffer(layer.layer_id)
        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        if (not keys.is_contiguous() or not values.is_contiguous()
                or keys.shape != values.shape or q.shape[1:] != keys.shape[1:]
                or q.dtype != keys.dtype or keys.dtype != values.dtype
                or q.dtype not in (torch.float16, torch.bfloat16)
                or metadata.attn_logits.shape[-1] != q.shape[-1]):
            raise ValueError("Prefix-load reuse requires equal contiguous Q/K/V head geometry")
        if save_kv_cache:
            pool.set_kv_buffer(layer, batch.out_cache_loc, k, v)
        output = torch.empty_like(q)
        self.launch(q, keys, values, plan, metadata.kv_indptr, metadata.kv_indices,
                    metadata.num_kv_splits, metadata.attn_logits, metadata.attn_lse,
                    output, layer.scaling, self.backend.max_kv_splits)
        self.calls += 1
        return output.flatten(1)

    def snapshot(self):
        return dict(attention_calls=self.calls, prepared_pairs=self.pairs,
                    prepared_common_positions=self.shared_positions,
                    counters_are_not_memory_traffic_measurements=True)


def install_shared_prefix_decode(executor):
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from .shared_prefix_decode_kernel import launch_shared
    bridge = executor.bridge
    backend = bridge.runner.attn_backend
    if (executor.sequences or type(backend) is not TritonAttnBackend
            or not backend.enable_deterministic or backend.split_tile_size != 256
            or backend.use_mla or backend.use_sliding_window_kv_pool
            or (backend.sliding_window_size or 0) > 0
            or bridge.runner.decode_cuda_graph_runner is not None
            or hasattr(backend, "native_packloop") or hasattr(backend, "unified_decode")
            or hasattr(bridge, "shared_prefix_decode")):
        raise ValueError("Prefix-load reuse requires an idle unmodified deterministic MHA executor")
    adapter = SharedPrefixDecode(backend, launch_shared)
    bridge.shared_prefix_decode = adapter
    backend.forward_decode = adapter.forward
    return adapter
