"""A physical 36-plane window shared by all policies on the same CUDA graphs."""
import torch
import triton
import triton.language as tl
from document_attention import _tail
from document_engine import Engine

@triton.jit
def _window(Q, K, V, Plan, Part, Norm, Routes, T: tl.constexpr,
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
        # The final document holds a moving recurrent band (0:32), coda
        # (32:34), then prelude (34:36). Only the long history is remapped.
        small = tl.where(depth < 2, depth + 34,
                         tl.where(depth >= 130, depth - 98, (depth - 2) % 32))
        layer = 132 * doc + tl.where(doc == LAST, small, depth)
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



class WindowAttention:
    def __init__(self,att):
        self.__dict__.update(vars(att))
        assert self.last==self.documents and self.nreq==self.documents+1
        self.storage=[torch.cat((x,x.new_full((2,*x.shape[1:]),float("nan")))) for x in self.prefix]
        # Legacy 34-plane loaders see their original view. The two extra
        # prelude planes are accounted for in every arm, including controls.
        self.prefix=[x[:-2] for x in self.storage]

    def __call__(self, table, q, k, v):
        r = len(q)
        indices = table[:, 3] * self.slots + table[:, 0]
        self.private[0].index_copy_(0, indices, k)
        self.private[1].index_copy_(0, indices, v)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        q = q.contiguous()
        _window[(r, 55, self.chunks)](
            q, *self.storage, table, self.part, self.norm, self.routes, self.t, 55, 96, self.s,
            self.chunks, 128, 16, self.last, num_warps=4, num_stages=1)
        _tail[(r, 55)](
            q, *self.private, table, self.part, self.norm, out, 55, 96,
            self.slots, self.t, self.chunks, triton.next_power_of_2(self.chunks),
            num_warps=4, num_stages=1)
        return out

class WindowEngine(Engine):
    def capture(self):
        assert self.final_band
        self.att=WindowAttention(self.att)
        self.window=None
        torch.cuda.empty_cache()
        super().capture()

    def run(self,name,rows):
        if not any(slot==self.n for slot,*_ in rows):
            return super().run(name,rows)
        # The input table always carries the TRUE layer for private KV.
        # The original checker only accepts R24. Validate against the
        # current transfer instead, preserving the same graph runner.
        assert self.window in range(4)
        first=2+32*self.window
        legal={"pre":(0,) if self.window==0 else (),
               "core":(first,first+16),"head":(130,)}[name]
        assert all(0<=slot<self.n or (slot==self.n and layer in legal) for slot,_,_,layer in rows)
        owners=self.owners
        self.final_band=False
        self.owners=(*owners,self.n)
        try:
            return super().run(name,rows)
        finally:
            self.final_band=True
            self.owners=owners
