"""Borrow a resident’s second recurrent band. Only two extra coda planes."""
import torch
import triton
import triton.language as tl
from document_attention import _tail
from document_engine import Engine

@triton.jit
def _borrow(Q, K, V, Plan, Part, Norm, Routes, T: tl.constexpr,
              HEADS: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
              CHUNKS: tl.constexpr, N: tl.constexpr, B: tl.constexpr, LAST: tl.constexpr):
    pack, h, chunk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    count = tl.load(Plan + pack * 6 + 5)
    if count != 0:
        first = tl.load(Plan + pack * 6 + 4)
        owner = tl.load(Plan + first * 6) // T
        doc = tl.load(Routes + 2 * owner).to(tl.int64)
        length = tl.load(Routes + 2 * owner + 1)
        depth = tl.load(Plan + first * 6 + 3)
        # Host assigns guest route to the donor after its last use of
        # layers 34..65. Private indices always keep the true layer.
        local = tl.where(depth >= 130, 132 * LAST + depth - 130,
                         132 * doc + depth - 64)
        layer = tl.where(owner == LAST, local, 132 * doc + depth)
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



class BorrowAttention:
    def __init__(self,att):
        self.__dict__.update(vars(att))
        assert self.last==self.documents and self.nreq==self.documents+1
        # Clone the shortened allocation so no view keeps a hidden band.
        self.prefix=[x[:132*self.documents+2].clone() for x in self.prefix]
        assert all(x.untyped_storage().nbytes()==x.numel()*x.element_size() for x in self.prefix)

    def __call__(self, table, q, k, v):
        r = len(q)
        indices = table[:, 3] * self.slots + table[:, 0]
        self.private[0].index_copy_(0, indices, k)
        self.private[1].index_copy_(0, indices, v)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        q = q.contiguous()
        _borrow[(r, 55, self.chunks)](
            q, *self.prefix, table, self.part, self.norm, self.routes, self.t, 55, 96, self.s,
            self.chunks, 128, 16, self.last, num_warps=4, num_stages=1)
        _tail[(r, 55)](
            q, *self.private, table, self.part, self.norm, out, 55, 96,
            self.slots, self.t, self.chunks, triton.next_power_of_2(self.chunks),
            num_warps=4, num_stages=1)
        return out

class BorrowEngine(Engine):
    def capture(self):
        assert self.final_band
        self.att=BorrowAttention(self.att)
        torch.cuda.empty_cache()
        super().capture()
