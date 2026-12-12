"""Measure head-to-host delay and keep token IDs off the bulk D2H queue."""
import torch
import triton
import triton.language as tl
from cuda.bindings import runtime


@triton.jit
def _publish(src,host,n,BLOCK:tl.constexpr):
    dst=tl.cast(host,tl.pointer_type(tl.int64))
    j=tl.arange(0,BLOCK)
    tl.store(dst+j,tl.load(src+j,j<n,other=0),j<n)


class Readout:
    """Wrap exactly the slice.tolist() at the tail of Engine.run('head')."""
    def __init__(self,e):
        self.graph,self.buf,self.output=e.graphs["head"]
        self.e=e
        src=self.output
        assert src.ndim==1 and src.dtype==torch.long and src.is_contiguous()
        self.host=torch.empty_like(src,device="cpu",pin_memory=True)
        rc,ptr=runtime.cudaHostGetDevicePointer(self.host.data_ptr(),0)
        if int(rc):
            raise RuntimeError(f"Unable to map the readout buffer: {rc}")
        self.ptr=int(ptr)
        self.block=triton.next_power_of_2(len(src))
        self.events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                     for _ in range(1024)]
        # Check the actual mapping and compile on the cluster outside timing.
        data=torch.arange(len(src),device=src.device,dtype=src.dtype)+12345
        self.host.fill_(-1)
        # Triton can specialize an integer extent (e.g. 1 or a multiple of 16).
        # Visit all slice lengths, including ragged batches, before any arm.
        for size in range(1,len(data)+1):
            self.publish(data[:size])
        torch.cuda.current_stream().synchronize()
        assert self.host.tolist()==data.tolist()

    def publish(self,x):
        _publish[(1,)](x,self.ptr,len(x),BLOCK=self.block,num_warps=1)

    def attach(self,style,origin):
        self.style=style
        self.origin=origin
        self.count=0
        self.e.graphs["head"]=(self.graph,self.buf,self)

    def __getitem__(self,key):
        self.slice=self.output[key]
        return self

    def tolist(self):
        x=self.slice
        a,b=self.events[self.count]
        self.count+=1
        a.record()
        if self.style=="list":
            v=x.tolist()
            b.record()
            return v
        if self.style=="direct":
            self.publish(x)
        else:
            assert self.style=="pinned"
            self.host[:len(x)].copy_(x,non_blocking=True)
        b.record()
        # The CPU only reads after the producer stream's event has completed.
        b.synchronize()
        return self.host[:len(x)].tolist()

    def report(self):
        self.e.graphs["head"]=(self.graph,self.buf,self.output)
        self.events[self.count-1][1].synchronize()
        return [[round(self.origin.elapsed_time(a),4),round(self.origin.elapsed_time(b),4)]
                for a,b in self.events[:self.count]]
