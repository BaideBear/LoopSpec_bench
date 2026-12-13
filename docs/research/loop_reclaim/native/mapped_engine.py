"""Physical private rows and mapped long KV bands for suspended Huginn streams."""
import torch
import triton
import triton.language as tl
from document_attention import _tail
from document_engine import Engine

@triton.jit
def _mapped(Q, K, V, Plan, Part, Norm, Routes, Pages, T: tl.constexpr,
              HEADS: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
              CHUNKS: tl.constexpr, N: tl.constexpr, B: tl.constexpr, LAST: tl.constexpr):
    pack, h, chunk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    count = tl.load(Plan + pack * 6 + 5)
    if count != 0:
        first = tl.load(Plan + pack * 6 + 4)
        owner = tl.load(Plan + first * 6) // T
        length = tl.load(Routes + 2 * owner + 1)
        depth = tl.load(Plan + first * 6 + 3)
        layer = tl.load(Pages + owner * 132 + depth).to(tl.int64)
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



class MappedAttention:
    def __init__(self,att):
        self.__dict__.update(vars(att))
        assert self.last==self.documents and self.nreq==self.documents+1
        # Clone the shortened allocation so no view keeps a hidden band.
        self.prefix=[x[:132*self.documents+2].clone() for x in self.prefix]
        assert all(x.untyped_storage().nbytes()==x.numel()*x.element_size() for x in self.prefix)

        self.pages=torch.arange((self.nreq+1)*132,dtype=torch.int32,device="cuda").view(-1,132)

    def __call__(self, table, q, k, v):
        r = len(q)
        indices = table[:, 3] * self.slots + table[:, 0]
        self.private[0].index_copy_(0, indices, k)
        self.private[1].index_copy_(0, indices, v)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        q = q.contiguous()
        _mapped[(r, 55, self.chunks)](
            q, *self.prefix, table, self.part, self.norm, self.routes, self.pages, self.t, 55, 96, self.s,
            self.chunks, 128, 16, self.last, num_warps=4, num_stages=1)
        _tail[(r, 55)](
            q, *self.private, table, self.part, self.norm, out, 55, 96,
            self.slots, self.t, self.chunks, triton.next_power_of_2(self.chunks),
            num_warps=4, num_stages=1)
        return out

class MappedEngine(Engine):
    def capture(self):
        assert self.final_band
        self.att=MappedAttention(self.att)
        torch.cuda.empty_cache()
        self.lanes=None
        super().capture()

    def run(self,name,rows):
        if self.lanes is None:
            return super().run(name,rows)
        assert self.final_band and len(self.lanes)==self.n+1
        allowed={"pre":(), "core":(98,114), "head":(130,)}[name]
        assert all(0<=i<self.n or (i==self.n and layer in allowed) for i,_,_,layer in rows)
        # The original graph indexes true layers and private positions.
        # Resolve logical request to physical private lane before row sorting.
        prev=self.owners
        self.owners=tuple(range(self.n+1))
        self.final_band=False
        try:
            return super().run(name,[(self.lanes[i],p,t,d) for i,p,t,d in rows])
        finally:
            self.owners=prev
            self.final_band=True
