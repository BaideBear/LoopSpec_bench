"""Share a KV tile load only when both queries reference every same physical slot."""
import triton
import triton.language as tl
from sglang.srt.layers.attention.triton_ops.decode_attention import _decode_softmax_reducev_fwd


@triton.jit
def _update(q, keys, values, positions, end, scale, maximum, total, accum):
    scores = tl.sum(q[None, :] * keys, 1)
    scores *= scale
    scores = tl.where(positions < end, scores, float("-inf"))
    next_max = tl.maximum(tl.max(scores, 0), maximum)
    rescale = tl.exp(maximum - next_max)
    probabilities = tl.exp(scores - next_max)
    accum *= rescale
    accum += tl.sum(probabilities[:, None] * values, 0)
    return next_max, total * rescale + tl.sum(probabilities, 0), accum


@triton.jit
def _shared_stage1(Q, K, V, Plan, Ptr, Slots, Partial, LSE, scale,
                   HEADS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                   SPLITS: tl.constexpr, N: tl.constexpr):
    group, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    first_q = tl.load(Plan + group * 4)
    second_q = tl.load(Plan + group * 4 + 1)
    common = tl.load(Plan + group * 4 + 2)
    stride = tl.load(Plan + group * 4 + 3)
    qs, starts, ends, maxima, totals, accum = (), (), (), (), (), ()
    ds, ns = tl.arange(0, BD), tl.arange(0, N)
    begin = split * stride
    for i in tl.static_range(2):
        qi = first_q if i == 0 else second_q
        start = tl.load(Ptr + qi, qi >= 0, other=0)
        length = tl.load(Ptr + qi + 1, qi >= 0, other=0) - start
        end = tl.minimum(begin + stride, length)
        q = tl.load(Q + (qi * HEADS + head) * D + ds,
                    (qi >= 0) & (ds < D), other=0.0)
        qs += (q,)
        starts += (start,)
        ends += (end,)
        maxima += (-float("inf"),)
        totals += (0.0,)
        accum += (tl.zeros((BD,), tl.float32),)
    last = tl.maximum(ends[0], ends[1])
    for tile in range(begin, last, N):
        positions = tile + ns
        # The full loaded tile must be common, including native end masking.
        shared = ((second_q >= 0) & (tile + N <= common)
                  & (tile + N <= ends[0]) & (tile + N <= ends[1]))
        if shared:
            slot = tl.load(Slots + starts[0] + positions)
            address = (slot[:, None] * HEADS + head) * D + ds[None, :]
            keys = tl.load(K + address, ds[None, :] < D, other=0.0)
            values = tl.load(V + address, ds[None, :] < D, other=0.0)
            m0, t0, a0 = _update(qs[0], keys, values, positions, ends[0], scale,
                                  maxima[0], totals[0], accum[0])
            m1, t1, a1 = _update(qs[1], keys, values, positions, ends[1], scale,
                                  maxima[1], totals[1], accum[1])
            maxima, totals, accum = (m0, m1), (t0, t1), (a0, a1)
        else:
            new_maxima, new_totals, new_accum = (), (), ()
            for i in tl.static_range(2):
                qi = first_q if i == 0 else second_q
                maximum, total, acc = maxima[i], totals[i], accum[i]
                if (qi >= 0) & (tile < ends[i]):
                    slot = tl.load(Slots + starts[i] + positions, positions < ends[i], other=0)
                    address = (slot[:, None] * HEADS + head) * D + ds[None, :]
                    valid = (positions[:, None] < ends[i]) & (ds[None, :] < D)
                    keys = tl.load(K + address, valid, other=0.0)
                    values = tl.load(V + address, valid, other=0.0)
                    maximum, total, acc = _update(qs[i], keys, values, positions, ends[i],
                                                  scale, maximum, total, acc)
                new_maxima += (maximum,)
                new_totals += (total,)
                new_accum += (acc,)
            maxima, totals, accum = new_maxima, new_totals, new_accum
    for i in tl.static_range(2):
        qi = first_q if i == 0 else second_q
        if (qi >= 0) & (begin < ends[i]):
            target = (qi * HEADS + head) * SPLITS + split
            tl.store(Partial + target * D + ds, accum[i] / totals[i], ds < D)
            tl.store(LSE + target, maxima[i] + tl.log(totals[i]))


def launch_shared(q, k, v, plan, ptr, slots, counts, scratch, lse, output, scale, splits):
    d, heads = q.shape[-1], q.shape[1]
    _shared_stage1[(len(plan), heads, splits)](
        q, k, v, plan, ptr, slots, scratch, lse, scale,
        heads, d, triton.next_power_of_2(d), splits, 64, num_warps=4, num_stages=2)
    _decode_softmax_reducev_fwd(scratch, lse, q, output, 1.0, v, ptr, counts, splits)
