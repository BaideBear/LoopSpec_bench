"""Verify matched-vs-trimmed private state, clocks, every graph and R32 token."""
from functools import partial
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import audit_eot
from audit_pace import modified,pace
from audit_rotation import payload
from carry_inputs import batch,config,STATES,GATES,FORMATS
from eot_inputs import digest,HERE,STOP
from eot_policy import admissions
from gate_audit import Reference
from horizon import arrivals
from pool_policy import path_order
from test_pool_log import change
from wire_live_audit import BYTES,sizes


def views(d,state):
    assert state in STATES
    p,t,z=[],[],[]
    for j,path in enumerate(d["initial"]):
        if j<8 or state=="all":
            p.append(path[:])
            t.append(d["candidates"][j][:])
            z.append(d["marked"][j])
        else:
            p.append([path[0]] if state in ("tip","short") else [0])
            t.append([d["anchors"][j]])
            z.append(False)
    source=d["initial"] if state in ("all","tip","reset") else p
    return p,t,z,source


def row(d,r,sz):
    mode,state,gate=r["policy"],r["state"],r["gate"]
    assert mode in FORMATS and state in STATES and gate in GATES
    assert r["arm"]=="blind9" and r["rate"]==20 and r["rep"]==0
    assert r["formats"]==[[] for _ in range(8)]+[[mode]*4 for _ in range(16)]
    assert r["peak"]>=r["before"]>=d["allocation"]["live"]
    p,t,z,source=views(d,state)
    assert (r["kept"],r["kept_ids"],r["kept_flags"],r["payload"])==(p,t,z,source)
    # Physical FIFO accounting is checked against the entire snapshot
    # offered to the worker. Only the retained prefix contributes to the
    # replay's depth-work identity, including the initial latent states.
    physical=pace(r)
    assert physical["copies"]==80
    logical=[]
    private=0
    for j,b,i,amount,start,finish in r["transfers"]:
        assert j in range(8,24) and -1<=b<4
        if b==-1:
            assert amount==4*1024*21120+payload(0,source[j])
            private+=amount
            charge=4*1024*21120+payload(0,p[j])
        else:
            assert amount==sz[j,b,mode]
            charge=BYTES
        logical.append([j,b,i,charge,start,finish])
    for j in range(8,24):
        assert [b for u,b,*_ in logical if u==j]==[-1]+path_order(source[j])
    assert physical["volume"]==private+sum(sz[j,b,mode] for j in range(8,24) for b in range(4))

    class Planner(Reference):
        def plan(self,active,paths,left,counts,done,marked):
            # Expose the physical transfer order only for a new lane.
            initial={j for j in active if j>=8 and (j,0) not in self.used}
            order=[source[j] if j in initial else path for j,path in enumerate(paths)]
            result=super().plan(active,order,left,counts,done,marked)
            assert len(result)==4*len(initial)
            assert {j for j,b,i in result}==initial
            return result

    def admit(kind,now,active,paths,left,queue,at,cfg):
        a=[source[j] if j in queue else v for j,v in enumerate(paths)]
        return admissions(kind,now,active,a,left,queue,at,cfg)

    model=d|dict(initial=p,candidates=t,marked=z)
    with patch.object(audit_eot,"Cache",partial(Planner,gate=gate)),patch.object(audit_eot,"admissions",admit):
        x=audit_eot.run(model,r|dict(transfers=logical))
    assert not x["never"] and not x["reloads"] and not x["ten"]
    onboard=[]
    waiting=[]
    steps=[]
    early=0
    for now,entered,done,moves,rows,end,marked in r["events"]:
        assert len(moves)==4*len(entered)
        assert {j for j,b,i in moves}==set(entered)
        ready=onboard[:done]
        onboard.extend(moves)
        waiting.extend(now-d["arrivals"][j] for j in entered)
        if any(k for j,i,path,k in rows):
            steps.append(end-now)
        for j,i,path,k in rows:
            if j>=8 and k:
                present={b for u,b,lane in ready if u==j}
                assert set(path[:k])<=present
                if len(present)<4:
                    assert gate!="full" and (gate!="root" or k==1)
                    early+=k
    assert len(waiting)==16 and len(steps)==x["graphs"]
    x.update(physical)
    x.update(arm=mode+"."+state+"."+gate,policy=mode,state=state,gate=gate,
        uploads=physical["volume"],private=private,rep=d["cfg"]["order"],batch=d["n"],population=24,
        tokens=sum(map(len,d["reference"])),horizon_ms=1050,step_ms=mean(steps),peak=r["peak"],
        early=early,initial=sum(map(sum,p[8:])),retained=sum(sum(seq[1:]) for seq in p[8:]),
        max_wait_ms=max(waiting),cold_hits=sum(j>=8 for j in x["passed"]))
    return x


def reject(d,r,sz):
    def edits():
        yield from modified(r)
        for k in ("kept","kept_ids","kept_flags","payload"):
            yield r[k],8,None
        yield r["formats"],8,[]
        yield r,"before",0
        yield r,"state","wrong"
        yield r,"gate","wrong"
    count=0
    for v,k,y in edits():
        with change(v,k,y):
            try:
                row(d,r,sz)
            except AssertionError:
                count+=1
            else:
                raise AssertionError((r["state"],r["gate"],k,y))
    return count


def audit(root,n,o,edits):
    f=root/f"carry{n}_{o}.json"
    d=json.loads(f.read_text())
    cfg=config(n,o)
    assert d["n"]==n and d["cfg"]==cfg and d["status"]=="ok"
    manifest=json.loads((root/"carry_inputs.json").read_text())[str(n)]
    b=batch(n)
    assert manifest["cfg"]==config(n,0)
    assert b.ids==d["ids"]==manifest["ids"] and b.fingerprints()==d["inputs"]==manifest["fp"]
    assert d["anchors"]==[seq[0] for seq in b.suffixes]
    assert d["arrivals"]==manifest["arrivals"]==arrivals(cfg["seed"],24,8,1050)
    assert len(d["reference"])==24 and d["peak"]==max(r["peak"] for r in d["runs"])
    for y in d["reference"]:
        assert 1<=len(y)<=32 and not set(y[:-1]).intersection(STOP) and (len(y)==32 or y[-1] in STOP)
    base=json.loads((root/"wire101_0.json").read_text())
    for k in ("model","device","cohort","torch","triton","events","staging","host_activations"):
        assert d[k]==base[k]
    for k in ("frames","lanes","rows","prefix","private","states","host_prefix"):
        assert d["allocation"][k]==base["allocation"][k]
    names=("gate_policy.py","carry_live.py","carry_inputs.py","carry_policy.py")
    assert d["sources"]==base["sources"]|{k:digest(HERE/k) for k in names}
    assert all(digest(HERE/k)==v for k,v in d["sources"].items())
    assert [".".join([r["policy"],r["state"],r["gate"],str(r["rate"])]) for r in d["runs"]]==cfg["arms"]
    audit_eot.warm(d)
    sz=sizes(d)
    rows=[row(d,r,sz) for r in d["runs"]]
    for m in FORMATS:
        def count(state):
            values={x["uploads"] for x in rows if x["policy"]==m and x["state"]==state}
            assert len(values)==1
            return values.pop()
        assert count("all")==count("tip")==count("reset")>=count("short")>=count("fresh")
    if edits:
        print("Rejected edits",sum(reject(d,r,sz) for r in d["runs"]))
    else:
        print(json.dumps(dict(n=n,order=o,file=f.name,sha256=digest(f),samples=rows,
              copies=sum(r["copies"] for r in rows),outputs=sum(r["tokens"] for r in rows)),indent=2))


if __name__=="__main__":
    audit(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),"--edits" in sys.argv)
