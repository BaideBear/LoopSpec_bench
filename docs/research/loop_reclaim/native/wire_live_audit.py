"""CPU-only audit of real encoded lengths, upload clocks, residency and every R32 output."""
from pathlib import Path
from statistics import mean
import json
import sys

from audit_eot import run,warm
from audit_pace import pace,modified
from audit_rotation import payload
from eot_inputs import HERE,STOP,digest
from horizon import arrivals
from test_pool_log import change
from wire_inputs import batch
from wire_policy import ARMS,UNIFORM,config,layout

BYTES=32*1024*21120


def sizes(d):
    assert len(d["checkpoint"])==2
    result={}
    for group,s in enumerate(d["checkpoint"],1):
        assert s["group"]==group and s["bad"]==[0]*64 and s["prefill_capture_ms"]>0
        assert s["scratch"]==1024*(3*337920+5316) and s["aux"]==4*(1024*292+1)
        assert len(s["banks"])==8*4*4
        for j,b,m,sz,ranks,wrong in s["banks"]:
            assert j//8==group and b in range(4) and m in UNIFORM[2:] and not wrong
            p=512 if m.startswith("x") else 1024
            assert 0<=ranks<=p and (not ranks or m in ("delta","xd"))
            assert sz%64==0 and p*5316<sz<BYTES and (j,b,m) not in result
            result[j,b,m]=sz
    for j in range(8,24):
        for b in range(4):
            result[j,b,"kv"]=BYTES
            result[j,b,"x"]=BYTES//2
            for left,right in (("delta","exp"),("xd","xe")):
                assert result[j,b,left]<=result[j,b,right]
    return result


def audit_row(d,r,sz):
    name=r["policy"]
    assert name in ARMS and r["arm"]=="blind9" and r["rate"] in (0,20) and r["rep"]==0
    choices=layout(name,d["initial"],d["cfg"]["seed"])
    assert r["formats"]==choices
    assert r["peak"]>=r["before"]>=d["allocation"]["live"]
    flow=pace(r)
    logical=[]
    seen=set()
    roots={}
    total=0
    issued={}
    for j,b,slot,size,start,finish in r["transfers"]:
        assert 8<=j<24 and -1<=b<4 and (j,b) not in seen
        seen.add((j,b))
        if b<0:
            charge=4*1024*21120+payload(0,d["initial"][j])
            issued[j]=start
        else:
            charge=sz[j,b,choices[j][b]]
            if b==d["initial"][j][0]:
                roots[j]=finish
        assert charge==size
        total+=size
        # The old page checker validates uncompressed KV layers. Only
        # replace accounting bytes after timing the physical payloads.
        logical.append([j,b,slot,BYTES if b>=0 else size,start,finish])
    assert len(seen)==80 and len(roots)==16 and total==flow["volume"]
    x=run(d,r|dict(transfers=logical))
    assert not x["never"] and not x["reloads"] and not x["ten"]
    entries={}
    steps=[]
    for now,enter,done,moves,rows,end,marked in r["events"]:
        assert len(moves)==4*len(enter)
        assert {(j,b) for j,b,slot in moves}=={(j,b) for j in enter for b in range(4)}
        for j in enter:
            entries[j]=now
        if any(k for j,i,p,k in rows):
            steps.append(end-now)
    assert len(entries)==16 and len(steps)==x["graphs"]
    x.update(flow)
    x.update(arm=name,logical=x["uploads"],uploads=total,step_ms=mean(steps),
        root_ms=mean(roots[j]-entries[j] for j in roots),rep=d["cfg"].get("order",0),
        expired=sum(entries[j]-d["arrivals"][j]>=500 for j in entries),
        cold_hits=sum(j>=8 for j in x["passed"]),warm_hits=sum(j<8 for j in x["passed"]),
        horizon_ms=d["cfg"]["horizon_ms"],population=24,tokens=sum(map(len,d["reference"])),
        batch=d["n"],peak=r["peak"])
    return x


def audit(root,n,rep):
    f=root/f"wire{n}_{rep}.json"
    d=json.loads(f.read_text())
    cfg=config(n,rep)
    assert d["status"]=="ok" and d["cfg"]==cfg and d["n"]==n
    prev=json.loads((root/"weave97.json").read_text())
    for k in ("model","device","cohort","torch","triton","events","host_activations","staging"):
        assert d[k]==prev[k]
    for k in ("frames","lanes","rows","prefix","private","states","host_prefix"):
        assert d["allocation"][k]==prev["allocation"][k]
    names=("wire_live.py","wire.cu","wire_frames.cu","wire_frame_build.sh","wire_api.py",
           "wire_inputs.py","wire_policy.py","rank_codec.py")
    assert d["sources"]==prev["sources"]|{k:digest(HERE/k) for k in names}
    assert all(digest(HERE/k)==v for k,v in d["sources"].items())
    b=batch(n)
    manifest=json.loads((root/"wire_inputs.json").read_text())[str(n)]
    assert d["inputs"]==b.fingerprints()==manifest["fp"]
    assert d["ids"]==b.ids==manifest["ids"] and d["anchors"]==[v[0] for v in b.suffixes]
    assert d["arrivals"]==arrivals(cfg["seed"],24,8,1050)
    assert len(d["reference"])==24 and d["peak"]==max(r["peak"] for r in d["runs"])
    for y in d["reference"]:
        assert 1<=len(y)<=32 and not set(y[:-1]).intersection(STOP)
        assert len(y)==32 or y[-1] in STOP
    assert [r["policy"]+"."+str(r["rate"]) for r in d["runs"]]==cfg["arms"]
    warm(d)
    sz=sizes(d)
    rows=[audit_row(d,r,sz) for r in d["runs"]]
    for arm in ARMS:
        assert len({x["uploads"] for x in rows if x["arm"]==arm})==1
    return dict(file=f.name,sha256=digest(f),n=n,order=rep,outputs=sum(x["tokens"] for x in rows),
        copies=sum(x["copies"] for x in rows),host_encoded=sum(v for (j,b,k),v in sz.items()
                 if k not in ("kv","x")),samples=rows)


def edits(d,rows,sz):
    count=0
    for r in rows:
        audit_row(d,r,sz)
        def generate():
            yield from modified(r)
            yield r["formats"],8,["wrong"]
            yield r,"before",0
            i=next(i for i,t in enumerate(r["transfers"]) if t[1]>=0)
            yield r["transfers"][i],3,1
        for v,k,y in generate():
            with change(v,k,y):
                try:
                    audit_row(d,r,sz)
                except AssertionError:
                    count+=1
                else:
                    raise AssertionError((r["policy"],k,y))
    return count


def test(root):
    # Reuse verified, uncompressed control traces as a CPU test fixture.
    # No results from this test enter the new service tables.
    d=json.loads((root/"weave97.json").read_text())
    rows=[]
    for r in d["runs"]:
        if r["rep"] or r["policy"] not in ("kv","all"):
            continue
        mode="kv" if r["policy"]=="kv" else "x"
        rows.append(r|dict(policy=mode,formats=layout(mode,d["initial"],d["cfg"]["seed"])))
    sz={(j,b,k):BYTES//(1+int(k=="x")) for j in range(8,24) for b in range(4) for k in ("kv","x")}
    assert len(rows)==4
    print("Previous raw-control trace tests, rejected edits",edits(d,rows,sz))
    for n in (101,102):
        c=config(n,0)
        assert c["arms"][::-1]==config(n,1)["arms"]
        assert len(set(c["arms"]))==24
        for pattern in (d["initial"],[[3,2,1,0],[2,0],[0],[3]]*6):
            a=layout("path",pattern,c["seed"])
            b=layout("permuted",pattern,c["seed"])
            inv=layout("back",pattern,c["seed"])
            for i in (8,16):
                assert sorted(a[i:i+8])==sorted(b[i:i+8])
            for i in range(8,24):
                assert a[i].count("xd")==2 and all(u!=v for u,v in zip(a[i],inv[i],strict=True))
                assert a[i][pattern[i][0]]=="delta"


if __name__=="__main__":
    root=Path(sys.argv[1])
    if "--test" in sys.argv:
        test(root)
    else:
        n,rep=map(int,sys.argv[2:4])
        if "--edits" in sys.argv:
            d=json.loads((root/f"wire{n}_{rep}.json").read_text())
            print("Rejected edits",edits(d,d["runs"],sizes(d)))
        else:
            print(json.dumps(audit(root,n,rep),indent=2))
