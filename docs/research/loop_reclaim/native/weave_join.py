"""Make a derived pair only from two complete, matching model executions."""
import json
from pathlib import Path
import sys

from weave_validate import config
from weave_policy import cfg_for
from eot_inputs import HERE,digest


def join(root,n):
    rows=[json.loads((root/f"weave{n}_{i}.json").read_text()) for i in (0,1)]
    a,b=rows
    assert a.keys()==b.keys()
    for k in a:
        if k not in ("runs","cfg","setup_peak","peak","checkpoint","allocation"):
            assert a[k]==b[k],k
    for k in a["allocation"]:
        if k!="live":
            assert a["allocation"][k]==b["allocation"][k]
    for i,d in enumerate(rows):
        assert d["cfg"]==config(n,i) and d["status"]=="ok" and d["n"]==n
        assert d["sources"]["weave_validate.py"]==digest(HERE/"weave_validate.py")
        assert all(r["rep"]==0 and r["before"]>=d["allocation"]["live"] for r in d["runs"])
        assert d["peak"]==max(r["peak"] for r in d["runs"])
        assert d["setup_peak"]>=d["allocation"]["live"]
        assert [r["policy"]+"."+str(r["rate"]) for r in d["runs"]]==d["cfg"]["arms"]
    # Both raw save orders are kept on disk. Select the matched save
    # replicate from the same process as the corresponding service data.
    checkpoints=[]
    for left,right in zip(a["checkpoint"],b["checkpoint"],strict=True):
        for k in ("bad","activation_bytes","group"):
            assert left[k]==right[k]
        for side in (left,right):
            assert len(side["save"])==18 and side["prefill_capture_ms"]>0 and side["prep_ms"]>0
            assert all(ms>0 for i,m,ms,size in side["save"])
        assert [(i,m,s) for i,m,ms,s in left["save"]]==[(i,m,s) for i,m,ms,s in right["save"]]
        checkpoints.append(left|dict(save=left["save"][:9]+right["save"][9:]))
    sources={k:v for k,v in a["sources"].items() if k!="weave_validate.py"}
    return a|dict(cfg=cfg_for(n,20),sources=sources,checkpoint=checkpoints,
        validation_sources={k:digest(HERE/k) for k in ("weave_validate.py","weave_join.py")},
        attempts=[dict(file=f"weave{n}_{i}.json",sha256=digest(root/f"weave{n}_{i}.json"),
             peak=x["peak"],live=x["allocation"]["live"],setup_peak=x["setup_peak"],
             prefill_capture_ms=sum(c["prefill_capture_ms"] for c in x["checkpoint"])) for i,x in enumerate(rows)],
        allocation=a["allocation"]|dict(live=min(x["allocation"]["live"] for x in rows)),
        runs=a["runs"]+[r|dict(rep=1) for r in b["runs"]],
        peak=max(x["peak"] for x in rows),setup_peak=max(x["setup_peak"] for x in rows))


if __name__=="__main__":
    print(json.dumps(join(Path(sys.argv[1]),int(sys.argv[2])),separators=(",",":")))
