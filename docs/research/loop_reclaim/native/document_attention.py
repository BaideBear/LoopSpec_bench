"""Two-pass BF16 attention for resident documents and private causal tails.

All reads use the exact requested loop and layer. The scheduler only changes
which queries can jointly load a physical tile. One CUDA graph shape per stage.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _document(Q, K, V, Plan, Part, Norm, Routes, T: tl.constexpr,
              HEADS: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
              CHUNKS: tl.constexpr, N: tl.constexpr, B: tl.constexpr, LAST: tl.constexpr):
    pack, h, chunk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    count = tl.load(Plan + pack * 6 + 5)
    if count != 0:
        first = tl.load(Plan + pack * 6 + 4)
        owner = tl.load(Plan + first * 6) // T
        doc = tl.load(Routes + 2 * owner).to(tl.int64)
        length = tl.load(Routes + 2 * owner + 1)
        layer = 132 * doc + tl.load(Plan + first * 6 + 3)
        # One optional compact document holds only physical layers 98..131.
        # The executor rejects any other stage on the extra row.
        if LAST >= 0:
            layer = tl.where(doc == LAST, layer - 98, layer)
        i = tl.arange(0, B)
        d = tl.arange(0, 128)
        n = chunk * N + tl.arange(0, N)
        qh = (first + i) * HEADS + h
        mask = (i[:, None] < count) & (d[None, :] < D)
        q = tl.load(Q + qh[:, None] * D + d[None, :], mask, 0.)
        addr = ((layer * HEADS + h) * S + n[:, None]) * D + d[None, :]
        kv_mask = (n[:, None] < length) & (d[None, :] < D)
        k = tl.load(K + addr, kv_mask, 0.)
        v = tl.load(V + addr, kv_mask, 0.)
        score = tl.dot(q, tl.trans(k)) * (1.0 / tl.sqrt(float(D)))
        score = tl.where(n[None, :] < length, score, -float("inf"))
        m = tl.max(score, 1)
        # Another document in this batch may be longer by multiple tiles.
        valid_tile = chunk * N < length
        w = tl.exp(score - tl.where(valid_tile, m, 0.)[:, None])
        denom = tl.sum(w, 1)
        y = tl.dot(w.to(v.dtype), v)
        which = qh * CHUNKS + chunk
        tl.store(Part + which[:, None] * D + d[None, :], y, mask)
        tl.store(Norm + which * 2, m, i < count)
        tl.store(Norm + which * 2 + 1, denom, i < count)


@triton.jit
def _tail(Q, K, V, Plan, Part, Norm, Out,
          HEADS: tl.constexpr, D: tl.constexpr, SLOTS: tl.constexpr,
          T: tl.constexpr, CHUNKS: tl.constexpr, BC: tl.constexpr):
    row, h = tl.program_id(0), tl.program_id(1)
    length = tl.load(Plan + row * 6 + 1)
    d = tl.arange(0, 128)
    qh = row * HEADS + h
    if length > 0:
        pos = tl.load(Plan + row * 6)
        layer = tl.load(Plan + row * 6 + 3)
        q = tl.load(Q + qh * D + d, d < D, 0.).to(tl.float32)
        n = tl.arange(0, T)
        a = ((layer * SLOTS + pos - length + 1 + n[:, None]) * HEADS + h) * D + d[None, :]
        valid = (n[:, None] < length) & (d[None, :] < D)
        k = tl.load(K + a, valid, 0.)
        v = tl.load(V + a, valid, 0.)
        score = tl.sum(q[None, :] * k, 1) * (1.0 / tl.sqrt(float(D)))
        score = tl.where(n < length, score, -float("inf"))
        c = tl.arange(0, BC)
        pc = qh * CHUNKS + c
        pm = tl.load(Norm + pc * 2, c < CHUNKS, -float("inf"))
        ps = tl.load(Norm + pc * 2 + 1, c < CHUNKS, 0.)
        m = tl.maximum(tl.max(pm, 0), tl.max(score, 0))
        w = tl.exp(score - m)
        scale = tl.exp(pm - m)
        z = tl.sum(ps * scale, 0) + tl.sum(w, 0)
        py = tl.load(Part + pc[:, None] * D + d[None, :],
                     (c[:, None] < CHUNKS) & (d[None, :] < D), 0.)
        out = tl.sum(scale[:, None] * py, 0) + tl.sum(w[:, None] * v, 0)
        tl.store(Out + qh * D + d, out / z, d < D)
    else:
        tl.store(Out + qh * D + d, 0., d < D)


def plan(rows, capacity, nreq, tail, split=False, owners=None):
    """Rows are (request, private length incl current, token, physical layer).

    Order must group the same physical layers. Padding writes to disjoint
    dummy slots. No real row reads those slots, even at the next step.
    """
    if not (0 < len(rows) <= capacity <= tail):
        raise ValueError("shape")
    data = [[nreq * tail + i, 0, 0, 0, 0, 0] for i in range(capacity)]
    seen = set()
    packs = []
    for i, (rid, length, token, layer) in enumerate(rows):
        if not (0 <= rid < nreq and 1 <= length <= tail and 0 <= layer < 132):
            raise ValueError("out of bounds")
        slot = rid * tail + length - 1
        if slot in seen:
            raise ValueError("overlapping write")
        seen.add(slot)
        data[i][:4] = [slot, length, token, layer]
        new_page = owners is not None and i and owners[rows[i-1][0]] != owners[rid]
        if split or i == 0 or rows[i-1][3] != layer or new_page or packs[-1][1] == 16:
            packs.append([i, 0])
        packs[-1][1] += 1
    for i, pair in enumerate(packs):
        data[i][4:] = pair
    return data, len(packs)


class Attention:
    def __init__(self, nreq, tail, prefix, width=2, documents=1, final_band=False):
        self.last = documents if final_band else -1
        capacity = width * nreq
        nreq += int(final_band)
        self.slots, self.t, self.s = (nreq + 1) * tail, tail, prefix
        self.nreq = nreq
        self.documents = documents
        self.routes = torch.tensor([[0, prefix]] * nreq + [[0, 1]], device="cuda")
        self.chunks = triton.cdiv(prefix, 128)
        opts = dict(device="cuda", dtype=torch.bfloat16)
        self.prefix = [torch.empty((132 * documents + 34 * int(final_band), 55, prefix, 96), **opts) for _ in range(2)]
        self.private = [torch.empty((132 * self.slots, 55, 96), **opts) for _ in range(2)]
        self.part = torch.empty((capacity, 55, self.chunks, 96), device="cuda")
        self.norm = torch.empty((capacity, 55, self.chunks, 2), device="cuda")

    def __call__(self, table, q, k, v):
        r = len(q)
        indices = table[:, 3] * self.slots + table[:, 0]
        self.private[0].index_copy_(0, indices, k)
        self.private[1].index_copy_(0, indices, v)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        q = q.contiguous()
        _document[(r, 55, self.chunks)](
            q, *self.prefix, table, self.part, self.norm, self.routes, self.t, 55, 96, self.s,
            self.chunks, 128, 16, self.last, num_warps=4, num_stages=1)
        _tail[(r, 55)](
            q, *self.private, table, self.part, self.norm, out, 55, 96,
            self.slots, self.t, self.chunks, triton.next_power_of_2(self.chunks),
            num_warps=4, num_stages=1)
        return out
