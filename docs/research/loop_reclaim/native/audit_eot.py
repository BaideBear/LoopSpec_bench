"""Independent EOS handling, address tracing, per-user reload bounds and graph reconstruction."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean,median
import sys

from audit_chain_runtime import update
from audit_rotation import payload,p95
from horizon import arrivals
from eot_policy import ARMS,Cache,admissions,LIMIT,settings
from eot_inputs import STOP,HERE,inputs,model,digest
from test_pool_log import change


def change_chain(t,p,marked,ys,done,cap):
    k=len(ys)
    q,z,out,lost,reject=update(t,p,list(range(k)),ys,done,cap)
    if out and out[0] in STOP:
        assert q==[] or q==[0]
        return [],[],False,out,lost,reject
    if not q:
        assert done+len(out)==cap
        return q,z,False,out,lost,reject
    if z[-1] in STOP:
        assert q[-1]==0 and len(z)>1
        q,z,flag=q[:-1],z[:-1],True
    else:
        flag=marked and k<len(p) and not reject
    assert all(v not in STOP for v in z)
    assert not flag or (min(q)>0 and len(q)+done+len(out)<cap)
    return q,z,flag,out,lost,reject


def warm(d):
    cfg=d["cfg"]
    assert len(d["warm_preds"])==cfg["n"]//8
    for i,group in enumerate(d["warm_preds"]):
        users=range(8*i,8*i+8)
        paths={j:[0] for j in users}
        toks={j:[d["anchors"][j]] for j in users}
        flags={j:False for j in users}
        assert len(group)==max(cfg["warm"][j] for j in users)
        for a,y in enumerate(group):
            seq=iter(y)
            for j in users:
                if a<cfg["warm"][j]:
                    vals=[next(seq) for _ in paths[j]]
                    paths[j],toks[j],flags[j],out,_,_=change_chain(
                        toks[j],paths[j],flags[j],vals,0,cfg["max_tokens"])
                    assert not out
            assert next(seq,None) is None
        for j in users:
            assert d["initial"][j]==paths[j] and d["candidates"][j]==toks[j]
            assert d["marked"][j] is flags[j]


def run(d,r):
    assert r["checked"] and r["match"]
    mode=r["arm"]
    at=d["arrivals"]
    N=len(at)
    w=[d["cfg"]["max_tokens"]]*N
    flags=d["marked"][:]
    signaled=set(j for j in range(N) if flags[j])
    revoked=Counter()
    claimed={}
    pending={}
    charges=Counter()
    records=[]
    paths=[p[:] for p in d["initial"]]
    toks=[p[:] for p in d["candidates"]]
    base=[0]*N
    complete=[0]*N
    active=list(range(8))
    waiting=set(range(8,N))
    lanes={i:i for i in range(8)}
    cache=Cache(mode)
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
        assert 0<=j<N and (-1<=b<4)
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
    for number,(now,entered,done,loads,rows,end,marked) in enumerate(r["events"]):
        assert start<=now<=end<=r["ms"]
        start=end
        for j in active[:]:
            if not paths[j]:
                cache.retire(j)
                active.remove(j)
                del lanes[j]
        queue=sorted(j for j in waiting if at[j]<=now)
        left=[limit-x for limit,x in zip(w,complete,strict=True)]
        assert entered==admissions(mode,now,active,paths,left,queue,at,d["cfg"])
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
        assert len(active)<=LIMIT[mode] and len(set(lanes.values()))==len(lanes)
        assert [x[0] for x in rows]==active
        mask=cache.ready(active,done)
        assert marked==[j for j in active if flags[j]]
        by_user=cache.allocate(active,paths,mask)
        assert loads==cache.plan(active,paths,left,by_user,done,marked)
        for j,b,slot in loads:
            v,k,i,size,begin,stop=next(moves)
            assert (v,k,i)==(j,b,slot) and 0<=i<36 and 0<=b<4 and j in active
            assert begin>=now-5 and tails[lanes[j]][0]==j and tails[lanes[j]][1]<=begin
            prior=frames.get(i)
            if prior and prior[0] in active:
                assert prior[2]<done and prior[3]<=begin
                who,depth=prior[:2]
                assert depth not in paths[who][:by_user[who]]
                hard=(len(paths[who])==left[who] and depth<min(paths[who]))
                soft=(not hard and flags[who] and depth<min(paths[who]))
                kind="hard" if hard else "soft" if soft else "other"
                if mode!="free":
                    assert hard or (soft and mode in ("seal","last"))
                    if soft:
                        assert len(paths[who])<=(3 if mode=="seal" else 1)
                        assert claimed.setdefault(who,revoked[who])==revoked[who]
                key=who,depth
                assert key not in pending
                pending[key]=len(records)
                records.append(dict(tick=number,victim=who,band=depth,recipient=j,
                    span=len(paths[who]),remaining=left[who],kind=kind,rev=revoked[who],again=None))
            if (j,b) in touched:
                record=records[pending.pop((j,b))]
                assert record["tick"]<number
                record["again"]=number
                charges[j,record["kind"]]+=1
                if mode!="free" and record["kind"]=="soft":
                    assert revoked[j]>record["rev"]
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
            assert toks[j][0]==(r["tokens"][j][complete[j]-1] if complete[j] else d["anchors"][j])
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
                was=flags[j]
                paths[j],toks[j],flags[j],out,waste,reject=change_chain(
                    toks[j],p,was,values[o:o+k],u,w[j])
                if was and paths[j] and not flags[j]:
                    revoked[j]+=1
                if flags[j]:
                    signaled.add(j)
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
    assert not waiting and len(assigned)==N-8 and complete==list(map(len,d["reference"])) and not any(paths)
    assert r["tokens"]==d["reference"] and len(records)==len(r["drops"])
    assert sum(charges.values())==reloads
    if mode!="free":
        for j in range(N):
            assert charges[j,"soft"]<=3 and charges[j,"hard"]<=3
            assert sum(x["victim"]==j and x["kind"]=="soft" for x in records)<=3
    assert next(moves,None) is None and len(spans)==cache.serial
    assert len(touched)<=N*4 and reloads==r["reloads"]==cache.repeats
    assert len(spans)==len(touched)-32+reloads and r["drops"]==cache.drops
    assert graphs==len(r["preds"])==len(r["read_events"])
    assert calls==r["calls"] and counts==r["rows"] and packs==r["packs"]
    assert 2*lost==r["stats"].get("waste",0)
    assert counts["core"]+2*sum(map(sum,d["initial"]))==8*sum(complete)+2*lost
    assert transitions==r["stats"].get("miss",0)+r["stats"].get("corrected",0)
    assert len(r["tokens"])==len(r["times"])==N
    assert bytes_sent==sum(4*unit+payload(base[j],d["initial"][j]) for j in range(8,N))+32*unit*len(spans)
    if LIMIT[mode]==9:
        assert not reloads and not r["drops"]
    passed=[]
    for j,ts in enumerate(r["times"]):
        assert len(ts)==complete[j] and ts==sorted(ts) and at[j]<ts[0]<=ts[-1]<=r["ms"]
        if all(t<=at[j]+500+100*i for i,t in enumerate(ts)):
            passed.append(j)
    times=[[t-at[j] for t in r["times"][j]] for j in range(8,N)]
    return dict(arm=mode,rep=r["rep"],ms=r["ms"],passed=passed,times=times,
                order=list(assigned),waits=[assigned[j]-at[j] for j in range(8,N)],
                blocked=blocking,ten=ten,graphs=graphs,rows=pages_busy,reloads=reloads,
                uploads=bytes_sent,evictions=len(cache.drops),rejected=transitions,records=records,
                never=4*N-len(touched),signaled=sorted(signaled),revoked=dict(sorted(revoked.items())),
                soft=sum(x["kind"]=="soft" for x in records),
                multi=sum(x["kind"]=="soft" and x["span"]>=2 for x in records),
                soft_reloads=sum(x["kind"]=="soft" and x["again"] is not None for x in records),
                maximum=max(sum(charges[j,k] for k in ("soft","hard","other")) for j in range(N)),
                first95=p95([t[0] for t in times]),
                long=max(durations)>2*median(durations),high=max(durations),lost=lost,
                first=mean(t[0] for t in times),p95=p95([t[-1] for t in times]),
                resident=mean(t[-1] for t in r["times"][:8]))


def audit(root,n):
    d=json.loads((root/f"eot{n}.json").read_text())
    cfg=dict(settings(n),horizon_ms=1400 if n==94 else 2500,cap=8,backed=True)
    assert d["cfg"]==cfg and d["n"]==n and d["status"]=="ok"
    assert d["arrivals"]==arrivals(cfg["seed"],cfg["n"],8,cfg["horizon_ms"])
    assert [(r["rep"],r["arm"]) for r in d["runs"]]==[
        (i,k) for i in range(2) for k in cfg["arms"][::1-2*i]]
    assert len(d["reference"])==cfg["n"]
    for s in d["reference"]:
        assert 1<=len(s)<=cfg["max_tokens"] and not set(s[:-1]).intersection(STOP)
        assert s[-1] in STOP or len(s)==cfg["max_tokens"]
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    assert d["model"]==meta["model_manifest_sha256"] and d["cohort"]==meta["cohort_sha256"]
    prior=json.loads((root/"traffic93.json").read_text())
    for k in ("device","torch","triton"):
        assert d[k]==prior[k]
    for k in ("frames","lanes","rows","prefix","private","states"):
        assert d["allocation"][k]==prior["allocation"][k]
    assert d["peak"]>=d["allocation"]["live"]
    assert d["allocation"]["host_prefix"]==cfg["n"]*132*1024*21120
    plan=json.loads((root/"eot_inputs.json").read_text())
    assert tuple(plan["stop"])==STOP
    assert all(digest(model()/k)==v for k,v in plan["files"].items())
    b,_=inputs(n)
    assert plan["batches"][str(n)]["inputs"]==d["inputs"]==b.fingerprints()
    assert d["ids"]==b.ids and d["anchors"]==[z[0] for z in b.suffixes]
    names=set(prior["sources"])-{"lease_runtime.py","lease_bench.py","spend_policy.py","spend_study.py"}
    names.update({"eot_inputs.py","eot_runtime.py","eot_policy.py","eot_bench.py"})
    assert set(d["sources"])==names,sorted(set(d["sources"])^names)
    for name,value in d["sources"].items():
        assert digest(HERE/name)==value,name
    warm(d)
    samples=[run(d,r) for r in d["runs"]]
    return dict(n=n,runs=len(samples),outputs=len(samples)*sum(map(len,d["reference"])),
                lengths=list(map(len,d["reference"])),stops=[y[-1] if y[-1] in STOP else None for y in d["reference"]],
                samples=samples)


def edits(r):
    for k in ("checked","match"):
        yield r,k,False
    a=next(event for event in r["events"] if event[1])
    yield a[1],0,0
    yield a,2,100000
    yield a,6,[-1]
    v=next(event[3][0] for event in r["events"] if event[3])
    yield v,2,(v[2]+1)%36
    b=r["events"][0][4][0]
    yield b,1,9
    yield b[2],0,4
    yield b,3,0
    yield r["transfers"][0],1,4
    yield r["transfers"][1],2,36
    yield r["transfers"][1],3,0
    yield r["transfers"][1],5,r["ms"]+20
    yield r["tokens"][0],-1,-9
    yield r["times"][8],0,-10.
    yield r,"reloads",r["reloads"]+1
    yield r["packs"],"core",1
    if r["drops"]:
        yield r["drops"][0],1,-3
    graph=0
    for t,ops,done,loads,rows,end,marked in r["events"]:
        pos=0
        for j,i,p,k in rows:
            if k and p[0]==3:
                yield r["preds"][graph],pos,-8
                return
            pos+=k
        graph+=int(pos>0)
    raise AssertionError("no R32")


def mutations(root,n):
    d=json.loads((root/f"eot{n}.json").read_text())
    count=0
    for r in d["runs"]:
        run(d,r)
        for v,k,y in edits(r):
            with change(v,k,y):
                try:
                    run(d,r)
                except AssertionError:
                    count+=1
                else:
                    raise AssertionError((r["arm"],k,y))
    return count


if __name__=="__main__":
    root,n=Path(sys.argv[1]),int(sys.argv[2])
    if "--edits" in sys.argv:
        print("Rejected edited records",mutations(root,n))
    else:
        print(json.dumps(audit(root,n),indent=2))
