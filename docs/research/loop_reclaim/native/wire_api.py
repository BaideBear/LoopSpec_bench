"""CUDA wrapper. Only feed trusted buffers emitted by this encoder."""
from ctypes import CDLL,c_int,c_void_p
from pathlib import Path
import struct
import torch

from rank_codec import N,HEADER,aligned

S=8*5280
INDEX=1328
KV_SHAPE=(2,32,55,1024,96)
X_SHAPE=(32,1024,5280)
PACKETS=1024
BLOCK=PACKETS*3*N+PACKETS*4*(1+INDEX)


def stream():
    return torch.cuda.current_stream().cuda_stream


class Wire:
    def __init__(self,path="wire.so"):
        lib=CDLL(str(Path(path).resolve()))
        self.enc=lib.encode_band
        self.enc.argtypes=[c_void_p,c_void_p,c_void_p,c_int,c_int,c_void_p]
        self.dec=lib.decode_band
        self.dec.argtypes=[c_void_p,c_void_p,c_int,c_int,c_int,c_void_p]
        self.workspace=torch.empty(PACKETS*292+1,dtype=torch.int32,device="cuda")
        self.buffer=torch.empty(BLOCK,dtype=torch.uint8,device="cuda")

    def encode(self,x,kv,delta):
        assert x.is_cuda and x.dtype==torch.bfloat16 and x.is_contiguous()
        assert tuple(x.shape)==(KV_SHAPE if kv else X_SHAPE)
        rc=self.enc(x.data_ptr(),self.buffer.data_ptr(),self.workspace.data_ptr(),kv,delta,stream())
        if rc:
            raise RuntimeError(("encode",rc))

    def layout(self,kv):
        import numpy as np
        p=1024 if kv else 512
        sizes=self.workspace[288*p:292*p+1].cpu().numpy()
        assert sizes[-1]==0
        h=sizes[:-1].reshape(p,4)
        ends=np.cumsum((h[:,3]+16+63)//64*64)+4*p*(INDEX+1)
        edges=[0]+[int(z) for z in ends[p//32-1::p//32]]
        assert len(edges)==33 and edges[-1]<=BLOCK
        assert all(a<b for a,b in zip(edges,edges[1:]))
        starts=self.buffer[:4*p].view(torch.int32).cpu().tolist()
        assert starts[0]==4*p*(INDEX+1) and starts[1:]==ends[:-1].tolist()
        return edges,starts,h.copy()

    def decode(self,dst,kv,first=0,count=None):
        assert dst.is_cuda and dst.is_contiguous() and dst.dtype==torch.bfloat16
        assert tuple(dst.shape)==(KV_SHAPE if kv else X_SHAPE)
        P=1024 if kv else 512
        count=P if count is None else count
        assert 0<=first<first+count<=P
        rc=self.dec(self.buffer.data_ptr(),dst.data_ptr(),kv,first,count,stream())
        if rc:
            raise RuntimeError(("decode",rc))
