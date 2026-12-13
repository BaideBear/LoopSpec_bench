"""Rebuild user, depth and physical frame ownership at every CUDA graph."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
import sys

from audit_chain_runtime import update
from audit_rotation import payload,p95
from horizon import arrivals
from pool_policy import ARMS,Cache,admissions,LIMIT
from traffic import checkpoints,profile


def run(d,r,policy=None):
    assert r["checked"] and r["match"]
    mode=r["arm"]
    at,w=d["arrivals"],d["work"]
    paths=[p[:] for p in d["initial"]]
    toks=[p[:] for p in d["candidates"]]
    base=list(map(len,d["base"]))
    complete=[0]*48
    active=list(range(8))
    waiting=set(range(8,48))
    lanes={i:i for i in range(8)}
    cache=Cache(mode) if policy is None else policy.Cache(mode)
    admit=admissions if policy is None else policy.admissions
    limit=LIMIT if policy is None else policy.LIMIT
    # Reconstruct physical addresses and *individual* copy completion
    # independently of the scheduler's residency table.
    frames={i:(i//4,i%4,-1,0.) for i in range(32)}
    touched={(j,b) for j,b,_,_ in frames.values()}
    tails={i:(i,0.) for i in range(8)}
    spans=[]
    unit=21120*d["cfg"]["length"]
    last=0.
    for j,b,i,size,t,end in r["transfers"]:
        assert 0<=t<=end and last<=t and end<=r["ms"]+5
        assert size==(4*unit+payload(base[j],d["initial"][j]) if b==-1 else 32*unit)
        assert 0<=j<48 and (-1<=b<4)
        last=end
    moves=iter(r["transfers"])
    calls=Counter()
    counts=Counter()
    packs=Counter()
    bytes_sent=lost=reloads=graphs=0
    start=0.
    seen=0
    durations=[]
    assigned={}
    transitions=0
    ten=pages_busy=0
    blocking=0.
    for number,(now,entered,done,loads,rows,end) in enumerate(r["events"]):
        assert start<=now<=end<=r["ms"]
        start=end
        for j in active[:]:
            if not paths[j]:
                cache.retire(j)
                active.remove(j)
                del lanes[j]
        queue=sorted(j for j in waiting if at[j]<=now)
        left=[limit-x for limit,x in zip(w,complete,strict=True)]
        assert entered==admit(mode,now,active,paths,left,queue,at,d["cfg"])
        for j in entered:
            assert j in queue and not complete[j] and j not in assigned and j>=8
            lane=min(set(range(10))-set(lanes.values()))
            lanes[j]=lane
            waiting.remove(j)
            active.append(j)
            assigned[j]=now
            v,k,i,size,begin,stop=next(moves)
            assert (v,k,i)==(j,-1,lane)
            assert begin>=now-5
            tails[i]=(j,stop)
            bytes_sent+=size
        assert seen<=done<=len(spans)
        seen=done
        if done:
            assert spans[done-1]<=end+5
        assert len(active)<=limit[mode] and len(set(lanes.values()))==len(lanes)
        assert [x[0] for x in rows]==active
        mask=cache.ready(active,done)
        by_user=cache.allocate(active,paths,mask) if policy is None else cache.allocate(active,paths,mask,left)
        assert loads==cache.plan(active,paths,left,by_user,done)
        for j,b,slot in loads:
            v,k,i,size,begin,stop=next(moves)
            assert (v,k,i)==(j,b,slot) and 0<=i<36 and 0<=b<4 and j in active
            assert begin>=now-5 and tails[lanes[j]][0]==j and tails[lanes[j]][1]<=begin
            prior=frames.get(i)
            if prior and prior[0] in active:
                assert prior[2]<done and prior[3]<=begin
                if policy is not None and cache.loan:
                    who,depth=prior[:2]
                    assert left[who]==len(paths[who]) and all(b>depth for b in paths[who])
            frames[slot]=(j,b,len(spans),stop)
            spans.append(stop)
            reloads+=int((j,b) in touched)
            touched.add((j,b))
            bytes_sent+=size
        n=sum(h for _,_,_,h in rows)
        assert 0<=n<=32
        if n:
            values=r["preds"][graphs]
            a,b=r["read_events"][graphs]
            assert now-5<=a<=b<=end+5
            assert len(values)==n
        else:
            assert done<len(spans) and spans[done]<=end+5
            values=[]
            blocking+=end-now
        o=pre=head=0
        for j,i,p,k in rows:
            assert paths[j]==p and p and len(toks[j])==len(p)
            assert k==by_user[j] and lanes[j]==i and tails[i][0]==j
            assert toks[j][0]==r["tokens"][j][base[j]+complete[j]-1]
            for depth in p[:k]:
                matches=[v for v in frames.values() if v[:2]==(j,depth)]
                assert any(index<done and loaded<=end+5 for _,_,index,loaded in matches)
                slot=cache.owner[j,depth]
                who,which,index,loaded=frames[slot]
                assert (who,which)==(j,depth) and index<done and loaded<=end+5
                pre+=depth==0
            if k:
                head+=1
                u=complete[j]
                paths[j],toks[j],out,waste,reject=update(toks[j],p,list(range(k)),values[o:o+k],u,w[j])
                complete[j]+=len(out)
                assert r["tokens"][j][base[j]+u:base[j]+complete[j]]==out
                assert r["times"][j][u:complete[j]]==[end]*len(out)
                lost+=waste
                transitions+=int(reject)
                o+=k
        if n:
            durations.append(end-now)
            ten+=int(len(active)==10)
            pages_busy+=n
            graphs+=1
            calls.update(pre=int(pre>0),core=2,head=1)
            counts.update(pre=pre,core=2*n,head=n)
            packs.update(pre=pre,core=2*n,head=head)
    assert not waiting and len(assigned)==40 and complete==w and not any(paths)
    assert next(moves,None) is None and len(spans)==cache.serial
    assert len(touched)==48*4 and reloads==r["reloads"]==cache.repeats
    assert len(spans)==160+reloads and r["drops"]==cache.drops
    assert graphs==len(r["preds"])==len(r["read_events"])
    assert calls==r["calls"] and counts==r["rows"] and packs==r["packs"]
    assert 2*lost==r["stats"].get("waste",0)
    assert counts["core"]+2*sum(map(sum,d["initial"]))==8*sum(w)+2*lost
    assert transitions==r["stats"].get("miss",0)+r["stats"].get("corrected",0)
    assert len(r["tokens"])==len(r["times"])==48
    assert bytes_sent==sum(132*unit+payload(base[j],d["initial"][j]) for j in range(8,48))+32*unit*reloads
    if mode in ("eight","nine","rank9","roll"):
        assert not reloads and not r["drops"]
    passed=[]
    for j,ts in enumerate(r["times"]):
        assert len(ts)==w[j] and ts==sorted(ts) and at[j]<ts[0]<=ts[-1]<=r["ms"]
        assert r["tokens"][j]==d["reference"][j][:base[j]+w[j]]
        assert r["tokens"][j][:base[j]]==d["base"][j]
        if all(t<=at[j]+500+100*i for i,t in enumerate(ts)):
            passed.append(j)
    times=[[t-at[j] for t in r["times"][j]] for j in range(8,48)]
    gc=r["gc"]
    assert len(gc)%2==0
    busy=0.
    for (a,kind,h),(b,stop,g) in zip(gc[::2],gc[1::2],strict=True):
        assert kind=="start" and stop=="stop" and h==g and a<=b
        busy+=max(0.,min(b,r["ms"])-max(a,0.))
    return dict(arm=mode,rep=r["rep"],ms=r["ms"],passed=passed,times=times,
                order=list(assigned),waits=[assigned[j]-at[j] for j in range(8,48)],
                blocked=blocking,ten=ten,graphs=graphs,rows=pages_busy,reloads=reloads,
                uploads=bytes_sent,evictions=len(cache.drops),rejected=transitions,gc_ms=busy,
                long=max(durations)>2*median(durations),high=max(durations),lost=lost,
                first=mean(t[0] for t in times),p95=p95([t[-1] for t in times]),
                resident=mean(t[-1] for t in r["times"][:8]))


def audit(root,n):
    seed,offset={85:(141,0),86:(145,3),87:(146,6)}[n]
    d=json.loads((root/f"traffic{n}.json").read_text())
    assert d["status"]=="ok" and d["repeats"]==2 and tuple(d["arms"])==ARMS[offset:]+ARMS[:offset]
    assert [(r["rep"],r["arm"]) for r in d["runs"]]==[(i,j) for i in range(2) for j in d["arms"][::1-2*i]]
    c=d["cfg"]
    assert c==dict(seed=seed,cap=8,initial=8,hot=2,pattern="fast",length=1024,backed=True,
                   tick_ms=40.,copy_ms=200/3,n=24,warm=12,horizon_ms=4000,stagger=True,committed=10)
    assert d["arrivals"]==arrivals(seed,48,8,4000)
    assert d["work"]==profile(seed,48,8,2,"fast")[1]
    assert (d["stops"],d["committed_only"])==checkpoints(c)
    assert d["initial"]==[([0] if j in d["committed_only"] else p) for j,p in enumerate(d["pre_drop"])]
    assert len(set(d["inputs"]))==len(set(d["ids"]))==48
    for j,p in enumerate(d["initial"]):
        assert p==sorted(set(p),reverse=True) and len(p)==len(d["candidates"][j])
        assert d["candidates"][j][0]==d["base"][j][-1]
    old=json.loads((root/"traffic82.json").read_text())
    for key in ("cfg","inputs","origins","ids","initial","pre_drop","work","base","reference",
                "arrivals","committed_only","stops","model","cohort","device","candidates","torch","triton"):
        if n==85 or key in ("model","cohort","device","torch","triton"):
            assert d[key]==old[key],key
    names={"pool_bench.py","pool_runtime.py","pool_memory.py","pool_policy.py",
           "booking.py","mapped_engine.py","admission_forecast.py","horizon.py"}
    for pattern in ("traffic*.py","rotation*.py","frontier*.py","document*.py"):
        names.update(p.name for p in Path(__file__).parent.glob(pattern))
    assert set(d["sources"])==names
    for name,sha in d["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==sha,name
    sizes=d["allocation"]
    assert sizes["frames"]==36 and sizes["lanes"]==10 and sizes["rows"]==32
    assert sizes["prefix"]==1192*21120*1024 and sizes["private"]==132*11*64*21120
    assert sizes["states"]==11*64*21120 and sizes["scratch"]==2*133*64*21120
    assert sizes["indices"]==10*64*133*8 and sizes["mapping"]==11*(132*4+16)
    assert d["peak"]>=sizes["live"]
    return dict(runs=len(d["runs"]),outputs=len(d["runs"])*sum(d["work"]),
                samples=[run(d,r) for r in d["runs"]])


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
