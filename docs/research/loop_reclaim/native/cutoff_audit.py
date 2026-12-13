"""Rebuild causal enqueue and physical completion orders separately on cluster CPU."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean,median
import sys

from audit_eot import change_chain,warm
from audit_rotation import payload,p95
from cutoff_inputs import config,batch,ARMS
from cutoff_policy import Dispatch,Job
from eot_inputs import HERE,STOP,digest
from eot_policy import admissions
from gate_audit import Reference
from horizon import arrivals
from test_pool_log import change
from wire_live_audit import sizes


def trace(d,r,sz):
    m=r["policy"]
    assert m in ("exp","delta") and r["dispatch"] in ARMS and r["rate"] in (16,20)
    assert r["formats"]==[[] for _ in range(8)]+[[m]*4 for _ in range(16)]
    offers=r["offers"]
    assert len(offers)==len(r["choices"])==len(r["issues"])==len(r["transfers"])==80
    assert r["epoch"]<=0 and 0<r["ms"]
    cost={j:{-1:4*1024*21120+payload(0,d["initial"][j]),
             **{b:sz[j,b,m] for b in range(4)}} for j in range(8,24)}
    assert all(offers[i][3]<=offers[i+1][3] for i in range(79))
    q=Dispatch(r["dispatch"],r["rate"],d["cfg"]["tick_ms"])
    n=0
    bill=done=prev=0.
    tickets={}
    end={}
    visible={}
    steps=[]
    waits=[]
    displaced=0
    for (t,count,index),(offer,start,stop,amount),(j,b,slot,size,begin,finish) in zip(
            r["choices"],r["issues"],r["transfers"],strict=True):
        assert n<=count<=80 and (count==80 or t<=offers[count][3])
        while n<count:
            who,band,address,at,price=offers[n]
            assert 8<=who<24 and -1<=band<4 and 0<=at<=t and cost[who][band]==price
            if band<0:
                q.admit(who,d["initial"][who],d["arrivals"][who],cost[who])
            assert (who,band) not in visible
            visible[who,band]=at
            q.accept(Job(who,band,address,price))
            n+=1
        task,k=q.pop(t-r["epoch"])
        assert task==Job(j,b,slot,size) and k==index and size==amount
        assert visible[j,b]==offer and (j,b) not in end
        assert 0<=offer<=t<=start<=stop<=r["ms"] and prev<=t and t+1e-5>=bill
        assert done<=begin<=finish<=r["ms"]+5 and start<=begin+5
        assert b<0 or end[j,-1]<=begin
        steps.append(start-t)
        waits.append(start-offer)
        displaced+=int(k>0)
        bill=start+amount/(r["rate"]*1e6)
        done=finish
        prev=stop
        end[j,b]=finish
        if b>=0:
            tickets[j,b]=len(tickets)
    assert n==80 and not q.queue and len(tickets)==64
    return tickets,end,dict(copies=80,uploads=sum(s for *_,s in offers),overtakes=displaced,
            decision_mean_ms=mean(steps),decision_max_ms=max(steps),decision_total_ms=sum(steps),
            queue_max_ms=max(waits),queue_mean_ms=mean(waits))


def row(d,r,sz):
    assert r["checked"] and r["match"] and r["tokens"]==d["reference"]
    assert r["arm"]=="blind9" and r["rep"]==0 and not r["drops"] and not r["reloads"]
    assert r["peak"]>=r["before"]>=d["allocation"]["live"]
    ticket,ends,stats=trace(d,r,sz)
    sequence=[ends[key] for key in ticket]
    cache=Reference("blind9","prefix")
    offers=iter(r["offers"])
    lanes={j:j for j in range(8)}
    frames={j:(j//4,j%4) for j in range(32)}
    pending=set(range(8,24))
    flags=d["marked"][:]
    at=d["arrivals"]
    active=list(range(8))
    paths=[p[:] for p in d["initial"]]
    toks=[p[:] for p in d["candidates"]]
    sent=[0]*24
    entries={}
    prior=seen=lost=miss=0
    durations=[]
    calls=Counter()
    counts=Counter()
    packs=Counter()
    for now,entered,done,loads,rows,end,marked in r["events"]:
        assert prior<=now<=end<=r["ms"]
        prior=end
        for j in active[:]:
            if not paths[j]:
                cache.retire(j)
                del lanes[j]
                active.remove(j)
        queue=sorted(j for j in pending if at[j]<=now)
        left=[32-x for x in sent]
        assert entered==admissions("blind9",now,active,paths,left,queue,at,d["cfg"])
        for j in entered:
            lanes[j]=min(set(range(10))-set(lanes.values()))
            pending.remove(j)
            entries[j]=now
            active.append(j)
            who,b,i,t,_=next(offers)
            assert (who,b,i)==(j,-1,lanes[j]) and now<=t<=end
        assert len(active)<=9 and seen<=done<=cache.serial
        seen=done
        if done:
            assert sequence[done-1]<=end+5
        # The device stream is serial. Only physically issued bands among
        # the first 'done' completions can be visible at this graph.
        for key in cache.loaded:
            cache.loaded[key]=ticket.get(key,-1)
            assert key[0]<8 or key in ticket
        masks={j:sum(1<<b for b in range(4) if (j,b) in cache.owner
                     and ticket.get((j,b),-1)<done) for j in active}
        by=cache.allocate(active,paths,masks)
        assert marked==[j for j in active if flags[j]]
        assert loads==cache.plan(active,paths,left,by,done,marked)
        assert len(loads)==4*len(entered)
        assert {(j,b) for j,b,_ in loads}=={(j,b) for j in entered for b in range(4)}
        for j,b,i in loads:
            who,band,slot,t,_=next(offers)
            assert (who,band,slot)==(j,b,i) and now<=t<=end and 0<=i<36
            assert i not in frames or frames[i][0] not in active
            frames[i]=(j,b)
        assert rows==[[j,lanes[j],paths[j],by[j]] for j in active]
        n=sum(by.values())
        if not n:
            assert done<cache.serial and sequence[done]<=end+5
            continue
        assert n<=32
        values=r["preds"][len(durations)]
        start,stop=r["read_events"][len(durations)]
        assert now-5<=start<=stop<=end+5 and len(values)==n
        durations.append(end-now)
        offset=head=pre=0
        for j,i,p,k in rows:
            assert p and len(toks[j])==len(p)
            assert toks[j][0]==(r["tokens"][j][sent[j]-1] if sent[j] else d["anchors"][j])
            for b in p[:k]:
                assert frames[cache.owner[j,b]]==(j,b)
                assert j<8 or (ticket[j,b]<done and ends[j,b]<=start+5 and ends[j,-1]<=start+5)
                pre+=int(b==0)
            if k:
                head+=1
                u=sent[j]
                paths[j],toks[j],flags[j],out,waste,reject=change_chain(
                    toks[j],p,flags[j],values[offset:offset+k],u,32)
                sent[j]+=len(out)
                assert r["tokens"][j][u:sent[j]]==out and r["times"][j][u:sent[j]]==[end]*len(out)
                lost+=waste
                miss+=int(reject)
                offset+=k
        calls.update(pre=int(pre>0),core=2,head=1)
        counts.update(pre=pre,core=2*n,head=n)
        packs.update(pre=pre,core=2*n,head=head)
    assert not pending and not any(paths) and len(entries)==16 and len(r["times"])==24
    assert sent==list(map(len,d["reference"]))==list(map(len,r["times"]))
    assert next(offers,None) is None and cache.serial==64 and not cache.repeats and not cache.drops
    assert calls==r["calls"] and counts==r["rows"] and packs==r["packs"]
    assert len(durations)==len(r["preds"])==len(r["read_events"])
    assert 2*lost==r["stats"].get("waste",0)
    assert miss==r["stats"].get("miss",0)+r["stats"].get("corrected",0)
    assert counts["core"]+2*sum(map(sum,d["initial"]))==8*sum(sent)+2*lost
    passed=[j for j,ts in enumerate(r["times"]) if all(t<=at[j]+500+100*i for i,t in enumerate(ts))]
    times=[[t-at[j] for t in r["times"][j]] for j in range(8,24)]
    return dict(**stats,batch=d["n"],rep=d["cfg"]["order"],cap=r["rate"],policy=r["policy"],
        dispatch=r["dispatch"],arm=r["policy"]+"."+r["dispatch"],ms=r["ms"],passed=passed,
        population=24,tokens=sum(sent),times=times,peak=r["peak"],waits=[entries[j]-at[j] for j in range(8,24)],
        horizon_ms=1050,rows=counts["head"],graphs=len(durations),lost=lost,step_ms=mean(durations),
        first95=p95([x[0] for x in times]),first=mean(x[0] for x in times),p95=p95([x[-1] for x in times]),
        resident=mean(ts[-1] for ts in r["times"][:8]),long=max(durations)>2*median(durations),
        max_wait_ms=max(entries[j]-at[j] for j in entries),
        max_restore_ms=max(ends[j,b]-at[j] for j,b in ticket),
        root_ms=mean(ends[j,d["initial"][j][0]]-entries[j] for j in entries))


def reject(d,r,sz):
    def edits():
        yield r["choices"][0],1,0
        yield r["choices"][0],2,-1
        yield r["choices"][1],0,-1
        yield r["offers"][1],4,1
        yield r["issues"][2],1,-1
        yield r["transfers"][3],2,-1
        yield r["transfers"][3],5,-1
        yield r["events"][0],2,64
        yield r["events"][0][4][0],3,16
        yield r["events"][0][4][0],1,99
        yield r["times"][0],0,-1
        yield r["tokens"][0],0,-1
        yield r["formats"],8,[]
        yield r,"before",0
    count=0
    for v,k,y in edits():
        with change(v,k,y):
            try:
                row(d,r,sz)
            except AssertionError:
                count+=1
            else:
                raise AssertionError((r["policy"],r["dispatch"],k,y))
    return count


def audit(root,n,rep,edits):
    f=root/f"cutoff{n}_{rep}.json"
    d=json.loads(f.read_text())
    cfg=config(n,rep)
    assert d["cfg"]==cfg and d["n"]==n and d["status"]=="ok"
    manifest=json.loads((root/"cutoff_inputs.json").read_text())[str(n)]
    b=batch(n)
    assert manifest["cfg"]==config(n,0)
    assert d["inputs"]==b.fingerprints()==manifest["fp"]
    assert d["ids"]==b.ids==manifest["ids"] and d["anchors"]==[v[0] for v in b.suffixes]
    assert d["arrivals"]==arrivals(cfg["seed"],24,8,1050)==manifest["arrivals"]
    assert len(d["reference"])==24 and d["peak"]==max(r["peak"] for r in d["runs"])
    for y in d["reference"]:
        assert 1<=len(y)<=32 and not set(y[:-1]).intersection(STOP)
        assert len(y)==32 or y[-1] in STOP
    base=json.loads((root/"wire101_0.json").read_text())
    for k in ("model","device","cohort","torch","triton","events","staging","host_activations"):
        assert d[k]==base[k]
    for k in ("frames","lanes","rows","prefix","private","states","host_prefix"):
        assert d["allocation"][k]==base["allocation"][k]
    names=("cutoff_live.py","cutoff_policy.py","cutoff_inputs.py","cutoff_feed.py")
    assert d["sources"]==base["sources"]|{k:digest(HERE/k) for k in names}
    assert all(digest(HERE/k)==v for k,v in d["sources"].items())
    assert [f'{r["policy"]}.{r["dispatch"]}.{r["rate"]}' for r in d["runs"]]==cfg["arms"]
    warm(d)
    sz=sizes(d)
    rows=[row(d,r,sz) for r in d["runs"]]
    for m in ("exp","delta"):
        assert len({x["uploads"] for x in rows if x["policy"]==m})==1
    if edits:
        print("Rejected edits",sum(reject(d,r,sz) for r in d["runs"]))
    else:
        print(json.dumps(dict(n=n,order=rep,file=f.name,sha256=digest(f),samples=rows,
              copies=sum(r["copies"] for r in rows),outputs=sum(r["tokens"] for r in rows)),indent=2))


if __name__=="__main__":
    audit(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),"--edits" in sys.argv)
