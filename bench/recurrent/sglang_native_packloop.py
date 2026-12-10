"""PackLoop with the arithmetic of deterministic SGLang split-KV decode."""
from contextlib import contextmanager
from itertools import accumulate, groupby

import torch


TILE_QUERIES = 2
SPLIT_TILE = 256
MIN_BLOCK = 32


def plan_geometry(extents):
    """Group adjacent queries only when their native split boundaries agree."""
    groups, lengths = [], []
    slot_base = 0
    for prefix, size in extents:
        if prefix < 0 or size < 1:
            raise ValueError("PackLoop requires nonempty causal chains")
        for stride, run in groupby(range(prefix + 1, prefix + size + 1), _split_stride):
            members = tuple(run)
            for i in range(0, len(members), TILE_QUERIES):
                pack = members[i:i + TILE_QUERIES]
                groups.append((slot_base, len(lengths), pack[0], len(pack), stride))
                lengths.extend(pack)
        slot_base += prefix + size
    if not groups or max(sum(lengths), slot_base) >= 2 ** 31:
        raise ValueError("PackLoop metadata must fit the native int32 index range")
    return groups, lengths


def _split_stride(length):
    count = (length + SPLIT_TILE - 1) // SPLIT_TILE
    unit = count * MIN_BLOCK
    return ((length + unit - 1) // unit) * MIN_BLOCK


class NativePackLoop:
    def __init__(self, backend, launch):
        self.backend = backend
        self.native_extend = backend.forward_extend
        self.launch = launch
        self.active = None
        self.kernel_calls = 0

    def prepare(self, rows, device):
        groups, lengths = plan_geometry((len(row.prefix), len(row.writes)) for row in rows)
        counts = [(n + SPLIT_TILE - 1) // SPLIT_TILE for n in lengths]
        if max(counts) > self.backend.max_kv_splits:
            raise ValueError("PackLoop exceeds SGLang's configured KV split capacity")
        ptr, splits = torch.tensor(
            [list(accumulate(lengths, initial=0)), counts + [0]], dtype=torch.int32, device=device,
        ).unbind()
        slots = torch.tensor([slot for row in rows for path in (row.prefix, row.writes) for slot in path],
                             dtype=torch.int64, device=device)
        return torch.tensor(groups, dtype=torch.int32, device=device), slots, ptr, splits[:-1]

    @contextmanager
    def scope(self, plan, *, expected_calls=None):
        if self.active is not None:
            raise ValueError("Nested packed SGLang forward")
        before = self.kernel_calls
        self.active = plan
        try:
            yield
            if expected_calls is not None and self.kernel_calls - before != expected_calls:
                raise ValueError("SGLang did not dispatch native PackLoop for every recurrent attention layer")
        finally:
            self.active = None

    def forward(self, q, k, v, layer, batch, save_kv_cache=True, sinks=None):
        if self.active is None:
            return self.native_extend(q, k, v, layer, batch, save_kv_cache, sinks)
        if (not batch.forward_mode.is_extend() or sinks is not None
                or layer.is_cross_attention or layer.logit_cap != 0
                or (layer.sliding_window_size or 0) > 0 or layer.xai_temperature_len > 0
                or layer.k_scale is not None or layer.v_scale is not None):
            raise ValueError("Native PackLoop only supports unquantized full causal MHA")
        groups, slots, ptr, splits = self.active
        pool = self.backend.token_to_kv_pool
        keys, values = pool.get_kv_buffer(layer.layer_id)
        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        if not (keys.is_contiguous() and values.is_contiguous() and keys.shape == values.shape
                and q.shape[1:] == keys.shape[1:] and len(q) == len(splits)
                and keys.dtype == values.dtype == q.dtype and q.dtype in (torch.float16, torch.bfloat16)):
            raise ValueError("Native PackLoop requires contiguous, equal-head K/V with matching FP16 or BF16 queries")
        if save_kv_cache:
            pool.set_kv_buffer(layer, batch.out_cache_loc, k, v)
        scratch = torch.empty((*q.shape[:2], self.backend.max_kv_splits, q.shape[-1]),
                              dtype=torch.float32, device=q.device)
        lse = torch.empty(scratch.shape[:-1], dtype=torch.float32, device=q.device)
        output = torch.empty_like(q)
        self.launch(q, keys, values, groups, slots, ptr, splits, scratch, lse, output, layer.scaling)
        self.kernel_calls += 1
        return output.flatten(1)


def install_native_packloop(runner):
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    from .sglang_native_packloop_kernel import launch_packed

    backend = runner.attn_backend
    if (type(backend) is not TritonAttnBackend or not backend.enable_deterministic
            or backend.split_tile_size != SPLIT_TILE or backend.use_mla
            or (backend.sliding_window_size or 0) > 0 or backend.use_sliding_window_kv_pool
            or runner.decode_cuda_graph_runner is not None
            or hasattr(backend, "unified_decode") or hasattr(backend, "native_packloop")):
        raise ValueError("Native PackLoop requires the unmodified deterministic eager Triton DECODE backend")
    adapter = NativePackLoop(backend, launch_packed)
    backend.native_packloop = adapter
    backend.forward_extend = adapter.forward
