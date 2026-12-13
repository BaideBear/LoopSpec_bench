"""Audit the recorded FIFO, actual device events, graph dependencies and service sequences."""
import json
from pathlib import Path
from statistics import mean
import sys

from audit_eot import run,warm,edits
from test_pool_log import change
from eot_inputs import HERE,digest
from pace_fifo import plan


def pace(r):
    cap=r["rate"]
    assert cap in (0,20,32)
    log=r["issues"]
    transfers=r["transfers"]
    assert len(log)==len(transfers)
    due=before=prior=0.
    moves=[]
    for now,entered,done,loads,rows,end,marked in r["events"]:
        moves.extend((now,end,j,-1) for j in entered)
        moves.extend((now,end,j,b) for j,b,i in loads)
    gaps=[]
    for (offer,start,stop,size),(j,b,_,count,dev,fin),(now,end,who,band) in zip(
            log,transfers,moves,strict=True):
        assert (who,band)==(j,b)
        assert now<=offer<=end and prior<=offer
        assert offer<=start<=stop<=r["ms"] and before<=start
        assert start<=dev+5 and stop<=r["ms"]
        assert count==size and 0<size<=32*21120*1024
        assert start+1e-5>=due
        gaps.append(start-max(offer,due))
        before=stop
        prior=offer
        due=start+size/(cap*1e6) if cap else 0.
    volume=sum(z[3] for z in log)
    if cap:
        assert volume<=cap*1e6*(log[-1][1]-log[0][1])+log[-1][-1]+2.
    busy=sum(end-begin for *_,begin,end in transfers)
    span=transfers[-1][-1]-transfers[0][-2]
    assert 0<busy<=span+1e-5
    return dict(cap=cap,copies=len(log),volume=volume,dma_ms=busy,span_ms=span,
        drain_gbs=volume/r["ms"]/1e6,span_gbs=volume/span/1e6,device_gbs=volume/busy/1e6,
        lag_mean_ms=mean(gaps),lag_max_ms=max(gaps),
        queue_mean_ms=mean(t-s for s,t,_,_ in log),queue_max_ms=max(t-s for s,t,_,_ in log))


def audit(root,n):
    d=json.loads((root/f"pace{n}.json").read_text())
    old=json.loads((root/f"eot{n}.json").read_text())
    assert d["status"]==old["status"]=="ok"
    for key in ("n","device","model","cohort","torch","triton","ids","inputs",
                "anchors","warm_preds","reference","arrivals","candidates","initial","marked","events"):
        assert d[key]==old[key],key
    for key in ("frames","lanes","rows","prefix","private","states","host_prefix"):
        assert d["allocation"][key]==old["allocation"][key]
    assert d["peak"]>=d["allocation"]["live"]
    assert d["cfg"]==old["cfg"]|dict(arms=plan(n))
    assert d["sources"]==old["sources"]|{k:digest(HERE/k) for k in ("pace_fifo.py","pace_bench.py")}
    for name,h in d["sources"].items():
        assert digest(HERE/name)==h
    assert [(x["rep"],x["arm"]+"."+str(x["rate"])) for x in d["runs"]]==[
        (rep,key) for rep in range(2) for key in plan(n)[::1-2*rep]]
    warm(d)
    samples=[]
    for r in d["runs"]:
        x=run(d,r)
        x.update(pace(r))
        assert x["uploads"]==x["volume"]
        samples.append(x)
    return dict(n=n,runs=len(samples),outputs=len(samples)*sum(map(len,d["reference"])),
                lengths=list(map(len,d["reference"])),samples=samples)


def modified(r):
    yield from edits(r)
    yield r["issues"][0],0,-1
    yield r["issues"][0],2,r["ms"]+5
    yield r["issues"][1],3,123
    if r["rate"]:
        # Amend only the actual submission time, leaving bytes untouched.
        i=next(i for i in range(1,len(r["issues"])) if
               r["issues"][i][0]<r["issues"][i-1][1]+r["issues"][i-1][3]/(1e6*r["rate"])-1.)
        yield r["issues"][i],1,r["issues"][i-1][1]+r["issues"][i-1][3]/(1e6*r["rate"])-.1


def mutations(root,n):
    d=json.loads((root/f"pace{n}.json").read_text())
    count=0
    for r in d["runs"]:
        run(d,r)
        pace(r)
        for v,k,y in modified(r):
            with change(v,k,y):
                try:
                    pace(r)
                    run(d,r)
                except AssertionError:
                    count+=1
                else:
                    raise AssertionError((r["arm"],r["rate"],k,y))
    return count


if __name__=="__main__":
    root,n=Path(sys.argv[1]),int(sys.argv[2])
    if "--edits" in sys.argv:
        print("Rejected edited records",mutations(root,n))
    else:
        print(json.dumps(audit(root,n),indent=2))
