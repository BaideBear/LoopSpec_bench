"""Regenerate per-depth BF16 key/value planes from the original projection inputs."""
import torch
import triton
import triton.language as tl


@triton.jit
def _write(KV,Bias,Freq,K,V,Offset,Stride:tl.constexpr):
    # A single projection weight served several loop depths. Separate them
    # again by writing loop-major, then head-major, as in the native cache.
    pos=tl.program_id(0)*8+tl.arange(0,8)
    head=tl.program_id(1)
    layer=tl.program_id(2)
    col=tl.arange(0,64)
    mask=col[None,:]<48
    h=head*96+2*col
    src=(layer*1024+pos[:,None])*Stride+h[None,:]
    rot=pos[:,None]*96+2*col[None,:]
    dst=(((Offset+layer*4)*55+head)*1024+pos[:,None])*96+2*col[None,:]
    k0=tl.load(KV+src,mask,0).to(tl.float32)
    k1=tl.load(KV+src+1,mask,0).to(tl.float32)
    b0=tl.load(Bias+h,col<48,0).to(tl.float32)
    b1=tl.load(Bias+h+1,col<48,0).to(tl.float32)
    # Eager Huginn rounds immediately after adding the bias.
    x=(k0+b0[None,:]).to(tl.bfloat16).to(tl.float32)
    y=(k1+b1[None,:]).to(tl.bfloat16).to(tl.float32)
    c=tl.load(Freq+rot,mask,0).to(tl.float32)
    s=tl.load(Freq+rot+1,mask,0).to(tl.float32)
    tl.store(K+dst,x*c-y*s,mask)
    tl.store(K+dst+1,y*c+x*s,mask)
    tl.store(V+dst,tl.load(KV+src+5280,mask,0),mask)
    tl.store(V+dst+1,tl.load(KV+src+5281,mask,0),mask)


def project(att,src,freq,out,offset,full):
    # src groups a single physical block across consecutive recurrences.
    group=len(src)
    assert src.is_contiguous() and src.shape==(group,1024,5280)
    assert att.chunks[0]==5280 and att.Wqkv.bias is None and att.qk_bias[1].is_contiguous()
    assert freq.numel()==1024*96 and freq.is_contiguous()
    if full:
        kv=att.Wqkv(src)[:,:,5280:]
    else:
        kv=torch.nn.functional.linear(src,att.Wqkv.weight[5280:])
    assert kv.stride()==(1024*kv.stride(1),kv.stride(1),1)
    _write[(128,55,group)](kv,att.qk_bias[1],freq,out[0],out[1],offset,kv.stride(1),
                             num_warps=4,enable_fp_fusion=False)
