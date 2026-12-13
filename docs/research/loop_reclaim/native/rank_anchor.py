"""Store an arbitrary raw recurrence plus forward differences. Version 2, mode 3 only."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from eot_inputs import digest
from rank_codec import HEADER,N,encode,rank,unrank,unpack,aligned


def replace_anchor(blob,x,index):
    # Requires the original anchor data from x at save time. Changing
    # the anchor after eviction is not free.
    version,mode,w,old,nsp,fixed,m=HEADER.unpack_from(blob)
    assert (version,mode,old,fixed)==(1,3,0,N//4) and 0<=index<8
    h=HEADER.pack(2,mode,w,index,nsp,fixed,m)
    return h+x[index].astype("<u2").tobytes()+blob[HEADER.size+fixed:]


def unpack_edges(blob):
    version,mode,w,p,nsp,fixed,m=HEADER.unpack_from(blob)
    assert (version,mode,fixed)==(2,3,N//4) and 0<=p<8 and 1<=w<=16
    assert len(blob)==aligned(HEADER.size+m) and m==fixed+N*7*w//64+2*nsp
    body=memoryview(blob)[HEADER.size:HEADER.size+m]
    root=np.frombuffer(body[:fixed],dtype="<u2").reshape(8,5280)
    mid=fixed+N*7*w//64
    code=unpack(body[fixed:mid],w).astype(np.int32)
    mask=code==(1<<w)-1
    assert mask.sum()==nsp
    code[mask]=np.frombuffer(body[mid:],dtype="<u2")
    delta=((code>>1)^-(code&1)).reshape(7,8,5280)
    return p,rank(root).astype(np.int32),delta


def decode(blob):
    p,root,delta=unpack_edges(blob)
    # Two independent scans can start from the same anchor. A single
    # requested recurrence needs only one path.
    out=np.empty((8,8,5280),dtype=np.uint16)
    out[p]=root.astype(np.uint16)
    if p:
        out[:p]=(root-delta[:p][::-1].cumsum(0,dtype=np.int32)[::-1]).astype(np.uint16)
    if p<7:
        out[p+1:]=(root+delta[p:].cumsum(0,dtype=np.int32)).astype(np.uint16)
    return unrank(out)


def check(x,original):
    hashes=[]
    for p in range(8):
        blob=replace_anchor(original,x,p)
        assert len(blob)==len(original)
        assert blob[HEADER.size+N//4:]==original[HEADER.size+N//4:]
        assert np.array_equal(x,decode(blob))
        hashes.append(sha256(blob).hexdigest())
    return hashes


def run(root,record):
    results=[]
    for r in record["rows"]:
        file=root/r["file"]
        assert digest(file)==r["sha256"]
        x=np.load(file,allow_pickle=False)
        for z in r["blocks"]:
            b=z["band"]
            v=x[z["block"],8*b:8*b+8,z["window"]].copy()
            original=encode(v,"loop")
            assert sha256(original).hexdigest()==z["packets"]["loop"]["sha256"]
            results.append(dict(source=sha256(original).hexdigest(),size=len(original),hashes=check(v,original)))
        print(r["file"],file=sys.stderr)
    return results


def test():
    a=np.arange(65536,dtype=np.uint16)
    for v in [np.resize(a,(8,8,5280)),np.random.default_rng(17).integers(
                    65536,size=(8,8,5280),dtype=np.uint16)]:
        check(v,encode(v,"loop"))
    # Under the reserved all-ones marker, equally large signed offsets
    # have identical spill decisions even if the edge is reversed.
    for w in range(1,17):
        def escape(u):
            z=u.astype(np.int32)
            z=(z+32768)%65536-32768
            return np.where(z<0,-2*z-1,2*z)>=(1<<w)-1
        assert np.array_equal(escape(a),escape(-a))


if __name__=="__main__":
    record=json.loads(Path(sys.argv[1]).read_text())
    if "--verify" in sys.argv:
        test()
        rows=json.loads(Path(sys.argv[2]).read_text())
        assert len(rows)==288
        for item,p in zip(rows,(z["packets"]["loop"] for r in record["rows"] for z in r["blocks"]),strict=True):
            assert item["source"]==p["sha256"] and item["size"]==p["size"]
            assert len(set(item["hashes"]))==8 and all(len(bytes.fromhex(h))==32 for h in item["hashes"])
        print("Checked anchor ledger, wraparound, all signed offsets and 16 escape widths.")
    else:
        print(json.dumps(run(Path(sys.argv[2]),record),separators=(",",":")))
