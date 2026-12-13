"""Reference CPU codec for n33. Each packet is independently addressable and padded."""
from struct import Struct
import numpy as np


HEADER=Struct("<BBBBIII")
SHAPE=(8,8,5280)
N=8*8*5280
PERM=np.array([2,6,0,4,1,5,3,7])
AXES=("generic","token","permuted","loop")


def rank(x):
    return x^np.where(x&32768,65535,32768).astype(np.uint16)


def unrank(y):
    return y^np.where(y&32768,32768,65535).astype(np.uint16)


def order(x,axis):
    if axis=="token":
        return x.swapaxes(0,1)
    if axis=="permuted":
        return x[PERM]
    assert axis=="loop"
    return x


def predict(x,axis):
    r=rank(order(x,axis)).astype(np.int32)
    delta=((r[1:]-r[:-1]+32768)&65535)-32768
    return np.where(delta<0,-2*delta-1,2*delta).astype(np.uint16).reshape(-1)


def restore(anchor,codes,axis):
    z=codes.astype(np.int32)
    delta=(z>>1)^-(z&1)
    tail=(rank(anchor).astype(np.int32)+delta.reshape(7,8,5280).cumsum(0,dtype=np.int32))&65535
    y=np.concatenate((anchor[None],unrank(tail.astype(np.uint16))))
    if axis=="token":
        return y.swapaxes(0,1)
    if axis=="permuted":
        return y[np.argsort(PERM)]
    assert axis=="loop"
    return y


def pack(x,bits):
    assert x.size%8==0 and x.max()<(1<<bits)
    return np.packbits((x.reshape(-1,1)>>np.arange(bits,dtype=np.uint16))&1,bitorder="little").tobytes()


def unpack(buf,bits):
    src=np.frombuffer(buf,dtype=np.uint8)
    v=np.unpackbits(src,bitorder="little").reshape(-1,bits)
    return (v<<np.arange(bits,dtype=np.uint16)).sum(1,dtype=np.uint16)


def aligned(n):
    return (n+63)//64*64


def emit(mode,width,base,fixed,codes):
    limit=(1<<width)-1
    spill=codes>=limit
    body=fixed+pack(np.minimum(codes,limit),width)+codes[spill].astype("<u2" if mode else "u1").tobytes()
    total=HEADER.size+len(body)
    record=HEADER.pack(1,mode,width,base,int(spill.sum()),len(fixed),len(body))+body
    return record.ljust(aligned(total),b"\0")


def generic(x):
    # Fixed 8-bit sign+mantissa lane, compact exponent lane with
    # 8-bit side bytes for exponent exceptions. Full rank differences
    # need 16-bit escapes.
    assert x.dtype==np.uint16 and x.shape==SHAPE
    a=x.reshape(-1)
    e=(a>>7)&255
    sm=((a>>8)&128)|(a&127)
    prefix=np.r_[0,np.bincount(e,minlength=256).cumsum()]
    options=[]
    for w in range(2,6):
        span=(1<<w)-1
        hist=prefix[span:]-prefix[:-span]
        base=int(hist.argmax())
        spills=N-int(hist[base])
        options.append((aligned(HEADER.size+N+N*w//8+spills),w,base))
    size,w,base=min(options)
    packet=emit(0,w,base,sm.astype(np.uint8).tobytes(),(e-base)&255)
    assert len(packet)==size
    return packet


def encode(x,axis):
    # Always measure a true predictive packet. Falling back to generic
    # is optional and charged using the mode already in the header.
    z=predict(x,axis)
    hist=np.bincount(z,minlength=65536).cumsum()
    anchor=order(x,axis)[0].astype("<u2").tobytes()
    size,w=min((aligned(HEADER.size+len(anchor)+len(z)*w//8+2*(len(z)-int(hist[(1<<w)-2]))),w)
               for w in range(1,17))
    packet=emit(AXES.index(axis),w,0,anchor,z)
    assert len(packet)==size
    return packet


def decode(packet):
    version,mode,w,base,nsp,fixed,m=HEADER.unpack_from(packet)
    assert version==1 and 0<=mode<len(AXES) and 1<=w<=16
    assert len(packet)==aligned(HEADER.size+m) and not any(packet[HEADER.size+m:])
    assert fixed==(N if not mode else N//4)
    n=N if not mode else N*7//8
    assert m==fixed+n*w//8+nsp*(2 if mode else 1)
    body=memoryview(packet)[HEADER.size:HEADER.size+m]
    end=fixed+n*w//8
    z=unpack(body[fixed:end],w)
    mask=z==(1<<w)-1
    assert z.size==n and mask.sum()==nsp
    z[mask]=np.frombuffer(body[end:],dtype="<u2" if mode else "u1")
    if not mode:
        sm=np.frombuffer(body[:fixed],dtype=np.uint8).astype(np.uint16)
        return (((sm&128)<<8)|(((z+base)&255)<<7)|(sm&127)).reshape(SHAPE)
    anchor=np.frombuffer(body[:fixed],dtype="<u2").reshape(8,5280)
    return restore(anchor,z,AXES[mode])
