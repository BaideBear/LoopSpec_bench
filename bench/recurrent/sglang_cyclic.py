"""Indexed, masked attention for cyclic roles on LoopSpec's SGLang model."""
from dataclasses import dataclass
from itertools import chain

import torch

from .loopcache_cyclic import PrefixKV, pack_cyclic_views


@dataclass(frozen=True, slots=True)
class IndexedGroup:
    rows: tuple[int, ...]
    prefix: tuple[int, ...]
    tail: tuple[int, ...]
    tail_mask: tuple[tuple[bool, ...], ...]


@dataclass(frozen=True, slots=True)
class IndexedLayer:
    writes: tuple[int, ...]  # In native model row order.
    groups: tuple[IndexedGroup, ...]

    def paths(self, selected):
        return {row: group.prefix + tuple(slot for slot, live in zip(group.tail, mask, strict=True) if live)
                for group in self.groups for row, mask in zip(group.rows, group.tail_mask, strict=True)
                if row in selected}


def lower_cyclic_layer(plan, views, row_indices, *, prefix_slots, scratch_slots, private_slots):
    """Resolve one request/layer into physical slots without expanding its prefix per query.

    The caller owns the leases. ``private_slots`` is keyed by (node, loop)
    and must include the current pass's private destinations.
    """
    groups = []
    for pack in pack_cyclic_views(plan, views):
        extent = max(views[row.id].prefix_length for row in pack.rows)
        prefix = prefix_slots(pack.prefix_loop, extent)
        if len(prefix) != extent:
            raise ValueError("Cyclic prefix is missing a physical slot")
        tail = tuple(
            prefix[kv.position] if isinstance(kv, PrefixKV)
            else scratch_slots[kv.row_id] if kv.private_loop is None
            else private_slots[kv.row_id[0], kv.private_loop]
            for kv in pack.tail
        )
        groups.append(IndexedGroup(tuple(row_indices[row.id] for row in pack.rows),
                                   prefix[:pack.prefix_length], tail, pack.tail_mask))
    return tuple(groups)


@dataclass(frozen=True, slots=True)
class IndexedMetadata:
    writes: torch.Tensor
    order: torch.Tensor | None
    inverse: torch.Tensor | None
    qo_indptr: torch.Tensor
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    prefix_lens: torch.Tensor
    max_queries: int
    mask: torch.Tensor
    mask_indptr: torch.Tensor


def stage_indexed_layer(layer, device, capacity, *, native_rows=frozenset()):
    """Stage packed metadata; transfer only the false entries of the short tail masks."""
    nrows = len(layer.writes)
    if not nrows or len(set(layer.writes)) != nrows or not layer.groups:
        raise ValueError("Each cyclic model row needs its own KV destination")
    query_order, covered, indices, lengths, masked = [], [], [], [], []
    qo, kv, masks = [0], [0], [0]
    for group in layer.groups:
        prefix, tail = len(group.prefix), len(group.tail)
        klen = prefix + tail
        if not group.rows or not klen or len(group.tail_mask) != len(group.rows):
            raise ValueError("Invalid cyclic query group or tail mask")
        covered.extend(group.rows)
        active = []
        for row, mask in zip(group.rows, group.tail_mask, strict=True):
            if len(mask) != tail or not (prefix or any(mask)):
                raise ValueError("Every cyclic query must have at least one visible key")
            if row in native_rows:
                continue
            offset = masks[-1] + len(active) * klen + prefix
            masked.extend(offset + j for j, visible in enumerate(mask) if not visible)
            active.append(row)
        if not active:
            continue
        qlen = len(active)
        query_order.extend(active)
        indices.extend(group.prefix)
        indices.extend(group.tail)
        lengths.append(prefix)
        qo.append(qo[-1] + qlen)
        kv.append(kv[-1] + klen)
        masks.append(masks[-1] + qlen * klen)
    if sorted(covered) != list(range(nrows)) or not native_rows <= set(covered):
        raise ValueError("Cyclic groups must cover each model row exactly once")
    if min(min(indices, default=capacity), min(layer.writes)) < 1 or max(max(indices, default=0), max(layer.writes)) > capacity:
        raise ValueError("Cyclic KV slots are out of bounds")
    if masks[-1] >= 2**31:
        raise ValueError("Cyclic mask exceeds the SGLang int32 offset limit")
    inverse = []
    if not native_rows:
        inverse = [0] * nrows
        for packed, native in enumerate(query_order):
            inverse[native] = packed
    permute = query_order != list(range(nrows))
    fields = [layer.writes, qo, kv, indices, lengths, masks, masked]
    if permute:
        fields.append(query_order)
        if inverse:
            fields.append(inverse)
    flat = torch.tensor(list(chain.from_iterable(fields)), dtype=torch.int32, device=device)
    writes, qo_ptr, kv_ptr, keys, prefix_lens, mask_ptr, rejects, *permutation = flat.split(
        [len(field) for field in fields])
    # SGLang's unified kernel expects a full row-major mask, including the prefix.
    mask = torch.ones(masks[-1], dtype=torch.bool, device=device)
    if masked:
        mask.index_fill_(0, rejects.long(), False)
    order = permutation[0].long() if permute else None
    restore = permutation[1].long() if len(permutation) == 2 else None
    # Match SGLang's unified KV index dtype: the kernel multiplies each slot
    # by the KV stride before pointer addition, which can overflow int32.
    return IndexedMetadata(writes.long(), order, restore, qo_ptr, kv_ptr, keys.long(),
                           prefix_lens, max((b - a for a, b in zip(qo, qo[1:])), default=0), mask, mask_ptr)


class CyclicTritonAttention:
    """ForwardContext backend for the pinned, unquantized full-attention roles."""

    def __init__(self, kv_pool, req_pool, layers, kernel, *, native=None):
        self.token_to_kv_pool, self.req_to_token_pool = kv_pool, req_pool
        self.layers, self.kernel = layers, kernel
        self.native = native

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        if (k is None or v is None or not save_kv_cache or kwargs or layer.is_cross_attention
                or layer.k_scale is not None or layer.v_scale is not None
                or (layer.sliding_window_size or -1) > 0 or layer.xai_temperature_len > 0):
            raise ValueError("Cyclic roles require unquantized, full self-attention")
        if layer.logit_capping_method != "tanh":
            raise ValueError("Cyclic Triton attention only supports tanh logit capping")
        meta = self.layers[layer.layer_id]
        if not len(q) == len(k) == len(v) == meta.writes.numel():
            raise ValueError("Cyclic Q/K/V rows must match the indexed KV destinations")
        pool = self.token_to_kv_pool
        pool.set_kv_buffer(layer, meta.writes, k, v)
        q = q.reshape(q.shape[0], layer.tp_q_head_num, layer.qk_head_dim)
        if self.native is not None:
            backend, batch, rows = self.native
            exact = backend.forward(q.index_select(0, rows).flatten(1), None, None, layer, batch, False)
            if not meta.max_queries:
                return exact
        keys, values = pool.get_kv_buffer(layer.layer_id)
        packed = q if meta.order is None else q.index_select(0, meta.order)
        out = q.new_empty((len(packed), layer.tp_q_head_num, layer.v_head_dim))
        self.kernel(packed, out, keys, values, 1.0, 1.0, meta.qo_indptr, meta.kv_indptr, meta.kv_indices,
                    meta.prefix_lens, meta.max_queries, custom_mask=meta.mask, mask_indptr=meta.mask_indptr,
                    sm_scale=layer.scaling, logit_cap=layer.logit_cap, is_causal=False)
        if self.native is not None:
            restored = out.new_empty((len(q), layer.tp_q_head_num * layer.v_head_dim))
            restored.index_copy_(0, meta.order, out.flatten(1))
            restored.index_copy_(0, rows, exact)
            return restored
        if meta.inverse is not None:
            out = out.index_select(0, meta.inverse)
        return out.flatten(1)
