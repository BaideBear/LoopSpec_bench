"""Audit real bytes, device completion, cache ownership, all readouts and checkpoint transfers."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean,median
import sys

from audit_eot import run as audit_graphs,warm
from audit_pace import pace,modified
from audit_rotation import payload
from eot_inputs import HERE,digest,model,STOP
from horizon import arrivals
from test_pool_log import change
from weave_policy import MODES,cfg_for,masks,BYTES,batch


def volume(name,n):
    return {"all":n*4,"kv":0}.get(name,n*2)


def verify_row(d,r):
    # The byte checks are on the real FIFO; completion and timing are not
    # altered when verifying the logical full-width planes consumed by attention.
    count=d["cfg"]["n"]
    name=r["policy"]
    assert r["arm"]=="blind9" and name in MODES and not r["reloads"]
    pattern=masks(name,d["initial"],d["cfg"]["seed"])
    assert pattern==r["masks"] and sum(map(len,pattern))==volume(name,count-8)
    assert r["peak"]>=r["before"]>=d["allocation"]["live"]
    q=pace(r)
    logical=[]
    loaded=set()
    hidden=[]
    direct=[]
    ends={}
    root={}
    rawsize=0
    for j,b,slot,size,begin,end in r["transfers"]:
        assert 8<=j<count and -1<=b<4 and (j,b) not in loaded
        loaded.add((j,b))
        if b==-1:
            expected=4*1024*21120+payload(0,d["initial"][j])
            assert size==expected
            rawsize+=expected
            ends[j]=end
        else:
            assert ends[j]<=begin
            assert size==(BYTES//2 if b in pattern[j] else BYTES)
            if b in pattern[j]:
                hidden.append([begin,end])
            else:
                direct.append([begin,end])
            if b==d["initial"][j][0]:
                root[j]=end
            rawsize+=BYTES
        logical.append([j,b,slot,BYTES if b>=0 else size,begin,end])
    assert len(loaded)==5*(count-8) and len(root)==count-8
    assert q["volume"]==rawsize-len(hidden)*BYTES//2
    x=audit_graphs(d,r|dict(transfers=logical))
    assert x["uploads"]==rawsize and not x["never"] and not x["ten"]
    x.update(q)
    touched=[]
    other=[]
    wait=[]
    resident=[]
    for now,incoming,done,moves,rows,end,marked in r["events"]:
        assert len(moves)==4*len(incoming)
        assert set((j,b) for j,b,s in moves)=={(j,b) for j in incoming for b in range(4)}
        wait.extend(root[j]-now for j in incoming)
        if any(k for _,_,_,k in rows):
            (touched if any(a<end and b>now for a,b in hidden) else other).append(end-now)
        resident.extend(1 for j,lane,p,k in rows if j<8 and k)
    assert len(touched)+len(other)==x["graphs"]
    assert len(wait)==count-8
    x.update(arm=name,uploads=q["volume"],logical=rawsize,rebuilds=len(hidden),
             step_ms=mean(touched+other),overlap_ms=touched,other_ms=other,
             h_ms=sum(b-a for a,b in hidden),k_ms=sum(b-a for a,b in direct),
             root_ready_ms=mean(wait),peak=r["peak"],cold_hits=sum(i>=8 for i in x["passed"]),
             warm_hits=sum(i<8 for i in x["passed"]),resident_steps=len(resident))
    return x


def audit(root,n):
    d=json.loads((root/f"weave{n}.json").read_text())
    cfg=cfg_for(n,20)
    assert d["cfg"]==cfg and d["status"]=="ok" and d["n"]==n
    N=cfg["n"]
    assert d["arrivals"]==arrivals(cfg["seed"],N,8,cfg["horizon_ms"])
    assert [(x["rep"],x["policy"]+"."+str(x["rate"])) for x in d["runs"]]==[
        (i,k) for i in range(2) for k in cfg["arms"][::1-2*i]]
    prior=json.loads((root/"pace96.json").read_text())
    for k in ("model","cohort","device","torch","triton","events"):
        assert d[k]==prior[k]
    for k in ("frames","lanes","rows","prefix","private","states"):
        assert d["allocation"][k]==prior["allocation"][k]
    assert d["allocation"]["host_prefix"]==N*132*1024*21120
    assert d["staging"]==BYTES//2 and d["host_activations"]==(N-8)*BYTES*2
    assert d["peak"]==max(r["peak"] for r in d["runs"])
    assert d["setup_peak"]>=d["allocation"]["live"]
    extra=("folded_kv.py","weave_bench.py","weave_policy.py","weave_device.py")
    assert d["sources"]==prior["sources"]|{k:digest(HERE/k) for k in extra}
    assert all(digest(HERE/k)==v for k,v in d["sources"].items())
    plan=json.loads((root/"weave_inputs.json").read_text())
    assert tuple(plan["stop"])==STOP and all(digest(model()/k)==v for k,v in plan["files"].items())
    b,_=batch(n)
    assert d["inputs"]==plan["batches"][str(n)]["inputs"]==b.fingerprints()
    assert d["ids"]==b.ids and d["anchors"]==[s[0] for s in b.suffixes]
    assert len(d["reference"])==N
    for seq in d["reference"]:
        assert 1<=len(seq)<=32 and not set(seq[:-1])&set(STOP)
        assert seq[-1] in STOP or len(seq)==32
    warm(d)
    assert [s["group"] for s in d["checkpoint"]]==list(range(1,N//8))
    saves={name:[0.,0.] for name in MODES}
    for block in d["checkpoint"]:
        assert block["bad"]==[0]*64 and block["activation_bytes"]==16*BYTES
        assert block["prefill_capture_ms"]>0 and block["prep_ms"]>0
        shift=block["group"]*3%len(MODES)
        order=MODES[shift:]+MODES[:shift]
        assert [(rep,k) for rep,k,ms,size in block["save"]]==[
            (i,k) for i in range(2) for k in order[::1-2*i]]
        for rep,k,ms,size in block["save"]:
            assert size==BYTES*32-volume(k,8)*(BYTES//2) and ms>0
            saves[k][rep]+=ms
    samples=[verify_row(d,r) for r in d["runs"]]
    assert len({x["uploads"] for x in samples if x["arm"] not in ("kv","all")})==1
    for x in samples:
        x["save_ms"]=saves[x["arm"]][x["rep"]]
    return dict(n=n,runs=len(samples),bit_checked=(N-8)*4*BYTES//2,
                outputs=len(samples)*sum(map(len,d["reference"])),copies=sum(x["copies"] for x in samples),
                lengths=list(map(len,d["reference"])),samples=samples)


def edits(root,n):
    d=json.loads((root/f"weave{n}.json").read_text())
    changes=Counter()
    for r in d["runs"]:
        verify_row(d,r)
        def cases():
            yield from modified(r)
            yield r["masks"],8,[-1]
            x=next(t for t in r["transfers"] if t[1]>=0)
            yield x,3,BYTES//2 if x[3]==BYTES else BYTES
            yield r,"before",0
        for v,k,y in cases():
            with change(v,k,y):
                try:
                    verify_row(d,r)
                except AssertionError:
                    changes[r["policy"]]+=1
                else:
                    raise AssertionError((r["policy"],r["rate"],k,y))
    return sum(changes.values())


if __name__=="__main__":
    root,n=Path(sys.argv[1]),int(sys.argv[2])
    if "--edits" in sys.argv:
        print("Rejected edits",edits(root,n))
    else:
        print(json.dumps(audit(root,n),indent=2))
