"""CPU tests of the live worker and audit. Synthetic choices are test fixtures only."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

from cutoff_feed import IssueThread
from cutoff_audit import row,reject,sizes
from cutoff_policy import order
from cutoff_inputs import ARMS


def threaded():
    changes={}
    for dispatch in ARMS:
        sent=[]
        def send(j,b,i,arg):
            sent.append((j,b,i))
            return arg[1]
        f=IssueThread(dispatch,20,40,send)
        f.epoch=perf_counter()
        # Hold the condition while creating the fixture, so every queue
        # sees exactly the same set of candidates at the first decision.
        with f.events:
            for j in reversed(range(8,16)):
                p=[3,2,1,0] if j%2 else [0]
                cost={b:1000000 for b in range(-1,4)}
                for b in order(p):
                    i=j%4 if b<0 else (j%6)*4+b
                    f.offer(j,b,i,((j,b),cost[b]),cost[b],(p,-j*10,cost) if b<0 else None)
        f.finish()
        assert [f.ticket(i)[0] for i in range(32)]==[(j,b) for j,b,_ in sent if b>=0]
        assert Counter(sent)==Counter((j,b,i) for j,b,i,*_ in f.offers)
        for j in range(8,16):
            assert [b for u,b,i in sent if j==u]==[b for u,b,*_ in f.offers if j==u]
        addresses={(b<0,i) for j,b,i in sent}
        for key in addresses:
            assert [j for j,b,i in sent if (b<0,i)==key]==[
                    j for j,b,i,*_ in f.offers if (b<0,i)==key]
        assert all(b[1]-a[1]+1e-9>=a[3]/2e10 for a,b in zip(f.log,f.log[1:]))
        changes[dispatch]=sum(k>0 for t,n,k in f.steps)
    assert not changes["fifo"] and max(changes.values())>0
    def fail(*args):
        raise ValueError("injected")
    f=IssueThread("fifo",20,40,fail)
    f.epoch=perf_counter()
    f.offer(8,-1,0,None,1,([0],0,{b:1 for b in range(-1,4)}))
    try:
        f.finish()
    except RuntimeError as e:
        assert isinstance(e.__cause__,ValueError)
    else:
        raise AssertionError("lost worker error")
    return changes


def fixtures(root):
    count=failures=0
    for n in (101,102):
        for o in (0,1):
            tag=f"wire{n}_{o}"
            d=json.loads((root/(tag+".json")).read_text())
            d["cfg"]["tick_ms"]=40.
            a=json.loads((root/(tag+"_audit.json")).read_text())
            sz=sizes(d)
            for r,expected in zip(d["runs"],a["samples"],strict=True):
                if r["rate"]!=20 or r["policy"] not in ("exp","delta"):
                    continue
                times=[x[0] for x in r["issues"]]
                r.update(dispatch="fifo",epoch=0.,
                    offers=[[j,b,i,t,size] for (j,b,i,size,*_),t in zip(r["transfers"],times,strict=True)],
                    choices=[[s,bisect_right(times,s),0] for t,s,_,_ in r["issues"]])
                x=row(d,r,sz)
                for k in ("passed","times","graphs","lost","rows","resident","first95","p95","uploads"):
                    assert x[k]==expected[k],k
                failures+=reject(d,r,sz)
                count+=1
    assert count==8 and failures==14*count
    return dict(fifo_fixtures=count,rejected=failures)


if __name__=="__main__":
    print(json.dumps(dict(reordered=threaded(),**fixtures(Path(sys.argv[1]))),indent=2))
