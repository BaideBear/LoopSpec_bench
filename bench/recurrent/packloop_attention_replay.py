"""Compare native attention layouts on the same inputs, outside the timed path."""
from itertools import chain

from .sglang_compat import DecodeRow, PackedRow


def replay_rows(packed):
    """Plan native forwards while retaining each query's original packed index."""
    packed = tuple(packed)
    if not packed:
        raise ValueError("Replay requires at least one causal chain")
    decode, offsets = [], {}
    for group, row in enumerate(packed):
        if not row.tokens or len(row.tokens) != len(row.writes):
            raise ValueError("Replay needs one KV destination per query")
        for i, token in enumerate(row.tokens):
            prefix = row.prefix + row.writes[:i]
            write = row.writes[i:i + 1]
            single_decode = DecodeRow(f"replay-{group}", token, len(prefix), prefix + write)
            offsets.setdefault(i, []).append((len(decode), single_decode, PackedRow((token,), prefix, write)))
            decode.append(single_decode)
    flat = tuple(range(len(decode)))
    # At each offset, a singleton EXTEND prefix never contains any destination
    # of that call. This uses the same staging invariant as actual forwards.
    layouts = {"decode_flat": [(flat, decode)], "decode_by_offset": [], "singleton_extend": [],
               "packed_extend": [(flat, packed)]}
    for group in offsets.values():
        indices, decode_rows, extend_rows = zip(*group, strict=True)
        layouts["decode_by_offset"].append((indices, decode_rows))
        layouts["singleton_extend"].append((indices, extend_rows))
    return layouts


def replay_attention(bridge, packed, captures, query_indices):
    """Evaluate post-write, unquantized MHA from real queries and resident KV.

    Call between forwards: staging replaces the bridge's scratch mapping and
    backend metadata. No physical KV slot is written. Captures contain native
    packed queries and outputs for each layer, in the same order as ``packed``.
    """
    import torch

    packed = tuple(packed)
    layouts = replay_rows(packed)
    captures, query_indices = tuple(captures), tuple(query_indices)
    backend = bridge.runner.attn_backend
    pool = bridge.runner.token_to_kv_pool
    writes = tuple(chain.from_iterable(row.writes for row in packed))
    count = len(writes)
    if (not captures or not query_indices or len(set(query_indices)) != len(query_indices)
            or min(query_indices) < 0 or max(query_indices) >= count):
        raise ValueError("Replay needs captured layers and valid, unique query indices")
    if getattr(backend, "use_mla", False):
        raise ValueError("Replay only supports unquantized MHA")

    device = bridge.mapping.device
    index = torch.tensor(query_indices, dtype=torch.long, device=device)
    slots = torch.tensor(writes, dtype=torch.long, device=device)
    native = {}
    for layer, q, actual in captures:
        layer_id = layer.layer_id
        key, value = pool.get_kv_buffer(layer_id)
        if (layer_id in native or layer.k_scale is not None or layer.v_scale is not None
                or q.dtype not in (torch.float16, torch.bfloat16)
                or not (q.dtype == key.dtype == value.dtype == actual.dtype)
                or q.device != device or actual.device != device
                or q.shape[0] != count or actual.shape[0] != count
                or key.ndim != 3 or value.ndim != 3):
            raise ValueError("Replay capture does not match the unquantized packed batch")
        native[layer_id] = (layer, q, key.index_select(0, slots), value.index_select(0, slots),
                            actual.reshape(count, -1).index_select(0, index))

    results = {layer_id: {} for layer_id in native}
    for layout, calls in layouts.items():
        decode = layout.startswith("decode_")
        attend = backend.forward_decode if decode else backend.forward_extend
        collected = {layer_id: torch.empty_like(values[-1]) for layer_id, values in native.items()}
        for positions, rows in calls:
            selection = {pos: i for i, pos in enumerate(positions)}
            extract = [(i, selection[pos]) for i, pos in enumerate(query_indices) if pos in selection]
            if not extract:
                continue
            keep, source = torch.tensor(extract, dtype=torch.long, device=device).T
            gather = None if len(positions) == count else torch.tensor(positions, dtype=torch.long, device=device)
            batch = bridge._stage(rows) if decode else bridge._stage_extend(rows)
            backend.init_forward_metadata(batch)
            for layer_id, (layer, q, k, v, _) in native.items():
                qs, ks, vs = (q, k, v) if gather is None else (
                    tensor.index_select(0, gather) for tensor in (q, k, v)
                )
                result = attend(qs, ks, vs, layer, batch, save_kv_cache=False)
                result = result.reshape(len(positions), -1).index_select(0, source)
                collected[layer_id].index_copy_(0, keep, result)
        for layer_id, actual in collected.items():
            expected = native[layer_id][-1]
            if actual.shape != expected.shape:
                raise AssertionError("Native attention output shape changed during replay")
            errors = (actual.float() - expected.float()).abs()
            if not torch.isfinite(errors).all().item():
                raise RuntimeError("Non-finite attention output in replay")
            changed = (actual != expected).sum(dim=-1).tolist()
            if layout == "packed_extend" and any(changed):
                raise RuntimeError("Same-layout replay did not reproduce the captured native output")
            results[layer_id][layout] = dict(changed=changed, max_abs=errors.amax(dim=-1).tolist())
    return results
