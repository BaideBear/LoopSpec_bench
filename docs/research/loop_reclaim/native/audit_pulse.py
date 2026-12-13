"""Reconstruct dispatch, graph budgets and all post-DMA dependencies on n33 (CPU)."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import sys

from audit_eot import warm
from audit_pace import modified
from audit_weave import verify_row,volume
from eot_inputs import HERE,digest
from pulse_policy import config,decision,CHUNK
from test_pool_log import change
from weave_policy import MODES,BYTES,batch


def full_times(d,r):
    # Device timestamps are relative to the same start event, which is
    # recorded a little before the host origin. Preserve both clocks.
    arm=r["schedule"]
    actions=r["grants"]
    groups=r["projections"]
    n=len(d["initial"])
    split=arm!="serial"
    assert len(actions)==len(groups)==(n-8)*4*(32//CHUNK)*split
    fences={}
    times=[]
    prior=host=copy=0.
    idx=0
    records=[]
    for j,b,slot,size,start,end in r["transfers"]:
        if b<0:
            continue
        assert fences.get(slot,0.)<=start
        stop=end
        if split:
            for a in range(0,32,CHUNK):
                x,y,z,arrive,begin,finish=groups[idx]
                who,band,at,tick,t,u,held=actions[idx]
                assert (j,b,a)==(x,y,z)==(who,band,at)
                assert start<=arrive<=end and copy<=arrive<=begin<finish<=r["ms"]+5
                assert prior<=begin and host<=t<=u<=r["ms"]
                assert t+5>=arrive and u<=begin+5
                assert isinstance(held,bool)
                assert 0<=tick<len(r["boundaries"])
                if idx>=2:
                    assert t+5>=groups[idx-2][-1]
                idx+=1
                prior,host,copy=finish,u,arrive
                stop=finish
        assert not times or times[-1]<=stop
        times.append(stop)
        fences[slot]=stop
        records.append((j,b,start,end,stop))
    assert idx==len(groups)
    return times,records


def check(d,r):
    x=verify_row(d,r)
    assert r["policy"]=="all" and r["rate"]==20 and r["rep"]==0
    times,records=full_times(d,r)
    arm=r["schedule"]
    at=d["arrivals"]
    cfg=d["cfg"]
    ticks=r["boundaries"]
    assert len(ticks)==len(r["events"])+1
    waiting=set(range(8,len(at)))
    started={}
    q=Counter()
    decisions=[]
    actual=[]
    releases=[]
    emitted=[0]*len(at)
    trace=r["grants"]
    pos=0
    pressure=[]
    for i,(stamp,limit,exc,count) in enumerate(ticks):
        assert 0<=stamp<=r["ms"] and count==pos
        if i<len(r["events"]):
            now,entered,done,moves,rows,end,marked=r["events"][i]
            assert now<=stamp<=end
            if done:
                # Independent checks on GPU readiness for the whole published
                # prefix. For idle waits the next *projection* must also finish.
                assert times[done-1]<=stamp+5
            if not any(k for j,l,p,k in rows):
                assert times[done]<=end+5
            for j in entered:
                waiting.remove(j)
                started[j]=now
            backlog=sum(at[j]<=now for j in waiting)
            left={j:32-emitted[j] for j,l,p,k in rows}
            args=(cfg["seed"],i,now,rows,marked,left,at,bool(backlog))
            assert (limit,exc)==decision(arm,*args)
            if decision("depth",*args)[0]==2:
                releases.append(end-now)
                # Use post-step outcomes for measurement only.
                actual.append(any(k and p==[3] and (j in marked or left[j]==1)
                    and r["times"][j][-1]==end for j,l,p,k in rows))
            if backlog and any(k for j,l,p,k in rows):
                pressure.append(end-now)
            for j,l,p,k in rows:
                emitted[j]+=int(k>0 and p[0]==3)
        else:
            assert (limit,exc)==(-1,[]) and stamp>=r["events"][-1][5]
        nxt,stop=(ticks[i+1][0],ticks[i+1][3]) if i+1<len(ticks) else (r["ms"],len(trace))
        assert stamp<=nxt and count<=stop<=len(trace)
        q["limited"]+=limit>=0
        for j,b,a,epoch,t,u,held in trace[count:stop]:
            assert epoch==i and stamp<=u<=nxt
            if held:
                assert i and t<=stamp and any(lo<=t<=s and z==0 and [j,b] not in e for lo,s,z,e in decisions)
                q["pauses"]+=1
                q["paused_ms"]+=u-t
            if limit==0:
                assert [j,b] in exc
                q["rescued"]+=1
            if limit>0:
                limit-=1
            pos+=1
        decisions.append((stamp,nxt,limit,exc))
    assert pos==len(trace) and emitted==list(map(len,r["tokens"]))
    assert not waiting and len(started)==len(at)-8
    root=[finish-started[j] for j,b,_,_,finish in records if b==d["initial"][j][0]]
    assert len(root)==len(at)-8 and min(root)>=-5
    failed=[j for j in started if j not in x["passed"]]
    assert all(j in failed for j in started if started[j]-at[j]>=500)
    for key in ("overlap_ms","other_ms","h_ms","k_ms","root_ready_ms"):
        x.pop(key)
    x.update(arm=arm,rep=cfg["order"],batch=d["n"],horizon_ms=cfg["horizon_ms"],
       tokens=sum(emitted),population=len(at),root_ready_ms=mean(root),queue_steps=pressure,
       candidates=releases,released=sum(actual),limited=q["limited"],pauses=q["pauses"],
       paused_ms=q["paused_ms"],rescued=q["rescued"],groups=len(trace),
       new_miss=len(failed),expired=sum(started[j]-at[j]>=500 for j in failed),
       admissions=[started[j] for j in started],openings=[started[j] for j in started][1:],
       dma_to_ready=mean(z-end for j,b,start,end,z in records))
    return x

def audit(root,n,rep):
    file=root/f"pulse{n}_{rep}.json"
    d=json.loads(file.read_text())
    cfg=config(n,rep)
    prior=json.loads((root/f"weave{n}.json").read_text())
    assert d["n"]==n and d["status"]=="ok" and d["cfg"]==cfg
    assert [r["schedule"] for r in d["runs"]]==cfg["arms"]
    for k in ("device","model","cohort","torch","triton","ids","inputs","anchors","reference",
              "initial","marked","candidates","events","warm_preds","arrivals","staging","host_activations"):
        assert d[k]==prior[k],k
    for k,v in prior["allocation"].items():
        if k!="live":
            assert d["allocation"][k]==v
    assert d["inputs"]==batch(n)[0].fingerprints()
    assert d["peak"]==max(r["peak"] for r in d["runs"])
    assert d["setup_peak"]>=d["allocation"]["live"]
    names=("pulse_bench.py","pulse_runtime.py","pulse_device.py","pulse_gate.py","pulse_policy.py")
    assert d["sources"]==prior["sources"]|{k:digest(HERE/k) for k in names}
    assert all(digest(HERE/k)==v for k,v in d["sources"].items())
    warm(d)
    assert [s["group"] for s in d["checkpoint"]]==list(range(1,cfg["n"]//8))
    for block in d["checkpoint"]:
        assert block["bad"]==[0]*64 and block["activation_bytes"]==16*BYTES
        assert block["prefill_capture_ms"]>0 and block["prep_ms"]>0
        shift=block["group"]*3%len(MODES)
        order=MODES[shift:]+MODES[:shift]
        assert [(p,k) for p,k,ms,size in block["save"]]==[
            (i,k) for i in range(2) for k in order[::1-2*i]]
        for p,k,ms,size in block["save"]:
            assert size==BYTES*32-volume(k,8)*(BYTES//2) and ms>0
    rows=[check(d,r) for r in d["runs"]]
    assert len({x["uploads"] for x in rows})==1
    return dict(file=file.name,sha256=digest(file),n=n,order=rep,outputs=sum(x["tokens"] for x in rows),
           groups=sum(x["groups"] for x in rows),copies=sum(x["copies"] for x in rows),samples=rows)


def edits(root,n,rep):
    d=json.loads((root/f"pulse{n}_{rep}.json").read_text())
    count=0
    for r in d["runs"]:
        check(d,r)
        def cases():
            yield from modified(r)
            yield r["boundaries"][0],1,99
            yield r["boundaries"][-1],3,-1
            if r["schedule"]!="serial":
                yield r["projections"][0],3,-10
                yield r["projections"][-1],5,r["ms"]+20
                yield r["grants"][0],3,-1
                yield r["grants"][1],2,7
                yield r["grants"][0],0,-1
                yield r["grants"][0],5,r["ms"]+1
        for v,k,y in cases():
            with change(v,k,y):
                try:
                    check(d,r)
                except AssertionError:
                    count+=1
                else:
                    raise AssertionError((r["schedule"],k,y))
    return count


if __name__=="__main__":
    root,n,rep=Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
    if "--edits" in sys.argv:
        print("Rejected edits",edits(root,n,rep))
    else:
        print(json.dumps(audit(root,n,rep),indent=2))
