"""Only n33 CPU. Each mode materializes a full byte string and decodes it."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from eot_inputs import HERE,digest,inputs
from rank_codec import AXES,HEADER,N,encode,decode,generic


def main(root):
    d=json.loads((root/"capture.json").read_text())
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    assert d["status"]=="ok" and d["model"]==meta["model_manifest_sha256"]
    assert all(digest(HERE/k)==v for k,v in d["source"].items())
    b,_=inputs(96)
    d["codec"]={f:digest(HERE/f) for f in ("rank_measure.py","rank_codec.py")}
    assert len(d["rows"])==9
    for i,r in enumerate(d["rows"]):
        j=i//3
        assert b.ids[j]==r["id"] and b.fingerprints()[j]==r["fp"]
        assert r["windows"]==[128+64*j,1000-64*j]
        assert r["kind"]==("input","key","value")[i%3]
        file=root/r["file"]
        r["sha256"]=digest(file)
        x=np.load(file,allow_pickle=False)
        assert tuple(r["shape"])==x.shape==(4,32,2,8,5280) and x.dtype==np.uint16
        assert not np.any(((x>>7)&255)==255)
        r["blocks"]=[]
        for a in range(4):
            for band in range(4):
                for win in range(2):
                    v=x[a,8*band:8*band+8,win].copy()
                    assert v.size==N
                    packets={}
                    for k,axis in enumerate(AXES):
                        buf=generic(v) if not k else encode(v,axis)
                        version,mode,w,base,count,fixed,m=HEADER.unpack_from(buf)
                        y=decode(buf)
                        assert version==1 and mode==k and y.dtype==np.uint16 and np.array_equal(y,v)
                        packets[axis]=dict(size=len(buf),width=w,base=base,spills=count,
                            sha256=hashlib.sha256(buf).hexdigest())
                    r["blocks"].append(dict(block=a,band=band,window=win,packets=packets))
        print(r["id"],r["kind"],file=sys.stderr)
    print(json.dumps(d,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
