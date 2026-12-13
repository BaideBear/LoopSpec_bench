"""Audit observed groups from independent row eligibility and the native EOS replay."""
from functools import partial
from pathlib import Path
import json
import sys
from unittest.mock import patch

import audit_eot
from audit_pace import modified
from eot_inputs import digest,HERE,STOP
from eot_policy import Cache
from frontier import need
from test_pool_log import change
from wire_early import inspect
import wire_live_audit as original
from gate_inputs import batch
from gate_policy import config,GATES,MODES


class Reference(Cache):
    def __init__(self,mode,gate):
        super().__init__(mode)
        self.gate=gate

    def allocate(self,active,paths,masks):
        # Independent sorted list of individual eligible positions. Rotate
        # the tie breaker at a row boundary, then take exactly 32 at most.
        ranked=[]
        for idx,j in enumerate(active):
            ready={b for b in range(4) if masks[j]&(1<<b)}
            for i,b in enumerate(paths[j]):
                if b not in ready:
                    break
                if len(ready)!=4 and (self.gate=="full" or (self.gate=="root" and i)):
                    break
                ranked.append((i,(idx-self.generation)%len(active),j))
        counts=dict.fromkeys(active,0)
        for i,_,j in sorted(ranked)[:32]:
            assert counts[j]==i
            counts[j]+=1
        return counts


def formats(name,paths,seed):
    if name in MODES:
        choice=[name]*4
    else:
        assert name in ("late","early")
        choice=["delta" if ((d>=2)==(name=="late")) else "exp" for d in range(4)]
    return [[] for _ in range(8)]+[choice[:] for _ in range(16)]


def row(d,r,sz):
    m,g=r["policy"],r["gate"]
    assert g in GATES
    assert m in MODES or (m in ("early","late") and g=="prefix")
    # Handle the two secondary format masks only in this audit process.
    # Leave the saved source and clock, scheduling and token checks intact.
    with patch.object(audit_eot,"Cache",partial(Reference,gate=g)), \
            patch.object(original,"ARMS",(*MODES,"early","late")), \
            patch.object(original,"layout",formats):
        a=original.audit_row(d,r,sz)
    # Admission enqueues all four bands. Each user always has the same
    # order, even though the global interleaving can change across runs.
    for j in range(8,24):
        order=[b for user,b,*_ in r["transfers"] if user==j]
        assert order==[-1]+sum(need(d["initial"][j]),[])
    w=inspect(d,r,a)
    if g=="full":
        assert w["partial_rows"]==0
    if g=="root":
        assert w["partial_drafts"]==0
    a.update(policy=m,gate=g,arm=m+"."+g,**{k:w[k] for k in (
        "partial_rows","partial_drafts","partial_users","partial_first","early","worst_lead")})
    return a


def reject_edits(d,r,sz):
    count=0
    def edits():
        yield from modified(r)
        yield r["formats"],8,["invalid"]*4
        yield r,"gate","invalid"
        yield r,"before",0
        i=next(i for i,t in enumerate(r["transfers"]) if t[1]>=0)
        yield r["transfers"][i],3,2
    for v,k,y in edits():
        with change(v,k,y):
            try:
                row(d,r,sz)
            except AssertionError:
                count+=1
            else:
                raise AssertionError((r["policy"],r["gate"],k,y))
    return count


def audit(root,n,order,edits=False):
    f=root/f"gate{n}_{order}.json"
    d=json.loads(f.read_text())
    c=config(n,order)
    assert d["n"]==n and d["cfg"]==c and d["status"]=="ok"
    manifest=json.loads((root/"gate_inputs.json").read_text())[str(n)]
    b=batch(n)
    assert b.ids==d["ids"]==manifest["ids"]
    assert b.fingerprints()==d["inputs"]==manifest["fp"]
    assert d["anchors"]==[s[0] for s in b.suffixes] and c["warm"]==manifest["warm"]
    assert d["arrivals"]==manifest["arrivals"]==original.arrivals(c["seed"],24,8,1050)
    assert manifest["arms"][::1-2*order]==c["arms"]
    assert len(d["reference"])==24
    for t in d["reference"]:
        assert 1<=len(t)<=32 and not set(t[:-1]).intersection(STOP)
        assert len(t)==32 or t[-1] in STOP
    base=json.loads((root/"wire101_0.json").read_text())
    for k in ("model","device","cohort","torch","triton","events","staging","host_activations"):
        assert d[k]==base[k]
    for k in ("frames","lanes","rows","prefix","private","states","host_prefix"):
        assert d["allocation"][k]==base["allocation"][k]
    assert set(d["sources"])==set(base["sources"])|{"gate_policy.py","gate_live.py","gate_inputs.py"}
    assert all(digest(HERE/k)==v for k,v in d["sources"].items())
    assert d["peak"]==max(r["peak"] for r in d["runs"])
    assert [f'{r["policy"]}.{r["gate"]}.{r["rate"]}' for r in d["runs"]]==c["arms"]
    audit_eot.warm(d)
    sz=original.sizes(d)
    rows=[row(d,r,sz) for r in d["runs"]]
    for m in (*MODES,"early","late"):
        assert len({r["uploads"] for r in rows if r["policy"]==m})==1
    if edits:
        print("Rejected edits",sum(reject_edits(d,r,sz) for r in d["runs"]))
        return
    return dict(n=n,order=order,file=f.name,sha256=digest(f),samples=rows,
                copies=sum(r["copies"] for r in rows),outputs=sum(r["tokens"] for r in rows))


if __name__=="__main__":
    result=audit(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),"--edits" in sys.argv)
    if result is not None:
        print(json.dumps(result,indent=2))
