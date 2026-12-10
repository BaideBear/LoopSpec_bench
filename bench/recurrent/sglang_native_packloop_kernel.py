"""Share KV tile loads without changing deterministic DECODE reductions."""
import triton
import triton.language as tl
from sglang.srt.layers.attention.triton_ops.decode_attention import _decode_softmax_reducev_fwd

from .sglang_native_packloop import TILE_QUERIES


@triton.jit
def _packed_stage1(
    Q, K, V, Plan, Slots, Partial, LSE,
    scale, HEADS: tl.constexpr, D: tl.constexpr,
    BD: tl.constexpr, N: tl.constexpr, WIDTH: tl.constexpr, SPLITS: tl.constexpr,
):
    pack = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    slot_base = tl.load(Plan + pack * 5)
    q_base = tl.load(Plan + pack * 5 + 1)
    first_length = tl.load(Plan + pack * 5 + 2)
    q_count = tl.load(Plan + pack * 5 + 3)
    kv_stride = tl.load(Plan + pack * 5 + 4)
    first = split * kv_stride
    last = tl.minimum(first + kv_stride, first_length + q_count - 1)
    if last > first:
        ds = tl.arange(0, BD)
        ns = tl.arange(0, N)
        qs, maxima, totals, accum = (), (), (), ()
        for i in tl.static_range(WIDTH):
            qi = tl.load(Q + ((q_base + i) * HEADS + head) * D + ds,
                         mask=(i < q_count) & (ds < D), other=0.0)
            qs += (qi,)
            maxima += (-float("inf"),)
            totals += (0.0,)
            accum += (tl.zeros((BD,), dtype=tl.float32),)
        for current in range(first, last, N):
            positions = current + ns
            slot = tl.load(Slots + slot_base + positions, positions < last, other=0)
            addr = (slot[:, None] * HEADS + head) * D + ds[None, :]
            valid = (positions[:, None] < last) & (ds[None, :] < D)
            keys = tl.load(K + addr, valid, other=0.0)
            values = tl.load(V + addr, valid, other=0.0)
            next_maxima, next_totals, next_accum = (), (), ()
            for i in tl.static_range(WIDTH):
                end = tl.minimum(first + kv_stride, first_length + i)
                e_max, e_sum, acc = maxima[i], totals[i], accum[i]
                if (i < q_count) & (current < end):
                    qk = tl.sum(qs[i][None, :] * keys, 1)
                    qk *= scale
                    qk = tl.where(positions < end, qk, float("-inf"))
                    n_e_max = tl.maximum(tl.max(qk, 0), e_max)
                    re_scale = tl.exp(e_max - n_e_max)
                    p = tl.exp(qk - n_e_max)
                    acc *= re_scale
                    causal_values = tl.where(positions[:, None] < end, values, 0.0)
                    acc += tl.sum(p[:, None] * causal_values, 0)
                    e_sum = e_sum * re_scale + tl.sum(p, 0)
                    e_max = n_e_max
                next_maxima += (e_max,)
                next_totals += (e_sum,)
                next_accum += (acc,)
            maxima, totals, accum = next_maxima, next_totals, next_accum
        for i in tl.static_range(WIDTH):
            if (i < q_count) & (first < first_length + i):
                dst = ((q_base + i) * HEADS + head) * SPLITS + split
                tl.store(Partial + dst * D + ds, accum[i] / totals[i], mask=ds < D)
                tl.store(LSE + dst, maxima[i] + tl.log(totals[i]))


def launch_packed(q, k, v, groups, slots, ptr, counts, scratch, lse, output, scale):
    # Runtime FP32 scale matches native DECODE; constexpr changes its rounding.
    d, heads = q.shape[-1], q.shape[1]
    splits = scratch.shape[2]
    _packed_stage1[(len(groups), heads, splits)](
        q, k, v, groups, slots, scratch, lse, scale, heads, d,
        triton.next_power_of_2(d), 64, TILE_QUERIES, splits, num_warps=4, num_stages=2,
    )
    _decode_softmax_reducev_fwd(scratch, lse, q, output, 1.0, v, ptr, counts, splits)
