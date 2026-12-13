"""Replay all partial-resolution decisions, layer transfers and R32 outputs on n33."""
from collections import Counter,deque
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

from audit_band import run as legacy,trace_paths,expected_selection
from audit_rotation import payload
from audit_traffic import p95
from continuation_report import metric
from horizon import arrivals
from suspend_prefix import check,feasible
from traffic import checkpoints,profile
from window import ARMS,MODES


def proposal(c,a,w,done,paths,owners,full,now,r):
    mode=r["arm"]
    if mode=="walk24":
        return expected_selection(c,a,w,done,paths,owners,full,now,"joint_fifo",r,{})
    dt,copy=c["tick_ms"],c["copy_ms"]
    vacancies=sorted(now+(w[j]-done[j]+3-paths[j][0][0])*dt for j in owners)
    waiting={j for j,t in enumerate(a) if t<=now and j not in full}
    if any(now-a[j]>=1250 for j in waiting) or vacancies[0]+copy+4*dt>now+750:
        return None
    pending=sum(done[j]>0 for j in waiting)
    free=vacancies[:]
    link=now
    options=[]
    while waiting:
        when=min(free)
        free.remove(when)
        def rank(j):
            if done[j]:
                return -2,r["times"][j][0]+750,j
            if when-a[j]>=1250:
                return -1,a[j],j
            d=paths[j][0][0]
            by=a[j]+500-dt*(4-d)
            return int(when+copy*(132-32*d)/132>by)+1,by,j
        j=min(waiting,key=rank)
        waiting.remove(j)
        p=paths[j][0]
        start=max(link,when)
        link=start+copy
        normal=start+copy*(132-32*p[0])/132+(4-p[0])*dt
        free.append(max(link,normal+(w[j]-done[j]-1)*dt))
        one=now+(4-p[0])*(dt+max(dt,copy*36/132))
        if done[j] or not one<=a[j]+500<normal:
            continue
        if mode=="guarded":
            if pending>=len(vacancies):
                continue
            q=(p+[0,0])[1:3]
            ready=vacancies[pending]+copy
            def next_time(t,d):
                return min(t+2*(4-d)*dt,max(ready,t)+(4-d)*dt)
            two=next_time(one,q[0])
            three=next_time(two,q[1])
            if two>a[j]+600 or three>a[j]+700:
                continue
        options.append((a[j],j))
    return min(options)[1] if options else None


def replay(d,r,transfer_cls=None):
    mode=r["arm"]
    limit=1 if mode=="first" or r.get("strategy")=="guarded_first" else 3
    split=None
    if "strategy" in r:
        from split_events import Transfers
        split=(transfer_cls or Transfers)(r)
    tick=0
    c=d["cfg"]
    a,w,t=d["arrivals"],d["work"],r["times"]
    base=list(map(len,d["base"]))
    unit=c["length"]*21120
    paths=trace_paths(d,r)
    owners=list(range(8))
    full=set(owners)
    ready=[[0.]*4 for _ in owners]
    done=[0]*len(w)
    staged={}
    saved={}
    win=None
    band=None
    due=0.
    moves=deque(r["transfers"])
    turns=deque(r["bands"])
    d2d=deque(r["d2d"])
    out=deque(r["displaced"])
    host=device=steps=0
    prev=0.
    assert not r["prefetch"]
    for now,changes,pending,offers,masks,rows,end in r["events"]:
        assert pending is None and not offers and prev<=now<=end<=r["ms"]
        prev=end
        assert len(masks)==8 and all(0<=x<=15 for x in masks)
        q={j for j,at in enumerate(a) if j not in full and at<=now}
        def key(j):
            if done[j]:
                return -2,t[j][0]+750,j
            if j==win:
                return -1.5,0,j
            if now-a[j]>=1250:
                return -1,a[j],j
            z=paths[j][0][0]
            last=a[j]+500-(4-z)*c["tick_ms"]
            return 1+int(now+c["copy_ms"]*(132-32*z)/132>last),last,j
        order=sorted(q,key=key)
        for i,b,act in changes:
            assert b in q and b>=8 and a[b]<=now
            p=paths[b][0]
            if i==8:
                assert act in ("select","reload")
                if act=="select":
                    assert masks==[15]*8 and all(done[j]<w[j] for j in owners)
                    assert b not in staged and not done[b] and len(changes)==1
                    assert b==proposal(c,a,w,done,paths,owners,full,now,r)
                    if win is not None:
                        j,size,begin,stop=out.popleft()
                        assert j==win and 1<=done[j]<=limit and begin>=due
                        assert now-2<=begin<=stop<=r["ms"]+2
                        assert size==payload(base[j]+done[j],paths[j][0])
                        if split:
                            split.retire("evicted",band,begin)
                        saved[j]=(size,stop)
                        host+=size
                    win=b
                    staged[b]=dict(at=now,start=p[0],loaded=[],ran=[],early=0)
                else:
                    assert win==b and band!=p[0] and done[b]<limit and (due<=now+2 or split and split.pending is not None)
                previous=band
                j,band,first,size,begin,due=turns.popleft()
                assert j==win and first==(act=="select") and band==p[0]
                assert now-2<=begin<=due<=r["ms"]+2
                assert size==(36*unit+payload(base[j],p) if first else 32*unit)
                if split and not first:
                    split.retire("overwritten",previous,begin)
                if first and saved:
                    assert max(stop for _,stop in saved.values())<=begin
                host+=size
                staged[b]["loaded"].append(band)
                continue
            assert b==order.pop(0)
            old=owners[i]
            assert done[old]==w[old] and max(ready[i])<=now+2
            assert act==("promote" if b==win else "resume" if done[b] else "enter")
            keep=None
            if b in staged:
                staged[b]["full"]=now
                staged[b]["restored"]=act
                assert done[b]==staged[b]["early"]
            if b==win:
                slot,j,size,keep=d2d.popleft()
                assert (i,b,band)==(slot,j,keep) and size==36*unit+133*64*21120
                device+=size
                win=None
            if act=="resume":
                assert b in saved and saved[b][0]==payload(base[b]+done[b],p)
            def first_use(k):
                return next((z for z,x in enumerate(p) if x<=k),len(p))
            for k in [-1]+sorted((k for k in range(4) if k!=keep),key=first_use):
                slot,x,y,h,offer,down,up,start,stop=moves.popleft()
                assert (slot,x,y,h)==(i,old,b,k) and not offer and not down
                assert now-2<=start<=stop<=r["ms"]+2
                if k==-1 and keep is not None:
                    assert not up and start>=due
                    ready[i][keep]=stop
                    if split:
                        split.retire("admitted",keep,start)
                elif k==-1:
                    assert up==4*unit+payload(base[b]+done[b],p)
                    if act=="resume":
                        assert stop>=saved[b][1]
                else:
                    assert up==32*unit
                    ready[i][k]=stop
                host+=up
            full.add(b)
            q.remove(b)
            owners[i]=b
        width=sum(k for i,p,k in rows)
        assert width<=32 and len(set(i for i,p,k in rows))==len(rows)
        if rows:
            assert width>0 and {i for i,p,k in rows if i<8}=={i for i,j in enumerate(owners) if done[j]<w[j]}
        if win is not None and done[win]<limit:
            assert paths[win][0][0]==band
        if transfer_cls is not None:
            split.observe(masks,rows,tick,now,end,win)
        for i,p,k in rows:
            if i==8:
                j=win
                assert j is not None and k==1 and p[0]==band and done[j]<limit
                if split and split.pending is not None:
                    split.acquire(j,band,tick,now,end)
                else:
                    assert due<=now+2
                staged[j]["ran"].append(band)
                staged[j]["early"]+=int(band==3)
                steps+=1
            else:
                j=owners[i]
                assert k==next((z for z,x in enumerate(p) if not masks[i]>>x&1),len(p))
                assert all(ready[i][x]<=end+2 for x in p[:k])
            assert paths[j].popleft()==p and p==sorted(set(p),reverse=True)
            assert 0<=min(p)<=max(p)<=3 and done[j]+len(p)<=w[j]
            emitted=0
            while done[j]<w[j] and t[j][done[j]]<=end:
                assert t[j][done[j]]==end
                done[j]+=1
                emitted+=1
            assert emitted==p[:k].count(3)
            if not k:
                assert paths[j][0]==p
            if i==8 and split:
                result=split.after(j,p,done[j],tick,now,end,unit)
                if result is not None:
                    band,due=result
                    host+=32*unit
                    staged[j]["loaded"].append(band)
        tick+=int(bool(rows))
    assert tick==len(r["heads"])
    assert not moves and not turns and not out and not d2d and win is None
    assert done==w and owners==r["final"] and len(full)==len(w) and not any(paths.values())
    assert len(saved)==r["stats"].get("rotations",0)
    assert steps==r["stats"].get("window_steps",0)
    assert sum(x["early"] for x in staged.values())==r["stats"].get("early",0)
    base_bytes=sum(132*unit+payload(base[j],d["initial"][j]) for j in range(8,len(w)))
    reloads=sum(len(x["loaded"])-1 for x in staged.values())
    assert host==base_bytes+32*unit*reloads+36*unit*len(saved)+2*sum(size for size,_ in saved.values())
    return dict(host=host,device=device,detail=staged,reloads=reloads,steps=steps,**(split.report() if split else {}))


def run(d,r,transfer_cls=None):
    assert r["match"] and r["checked"]
    if r["arm"] in MODES:
        data=replay(d,r,transfer_cls)
    else:
        x=legacy(d,r)
        count=len(x["advanced"])
        if r["arm"]==ARMS[0]:
            count=sum(act=="visit" for _,changes,*_ in r["events"] for i,j,*kind in changes for act in kind)
        data=dict(host=x["host_bytes"],device=x["d2d_bytes"],detail={},reloads=0,steps=count)
    assert len(d["work"])==len(r["times"])==len(r["tokens"])
    xs=[]
    for j,(ts,tokens) in enumerate(zip(r["times"],r["tokens"],strict=True)):
        base=d["base"][j]
        assert ts==sorted(ts) and d["arrivals"][j]<ts[0]<=ts[-1]<=r["ms"]
        assert len(ts)==d["work"][j] and len(tokens)==len(base)+len(ts)
        assert tokens==d["reference"][j][:len(tokens)] and tokens[:len(base)]==base
        xs.append(metric(ts,d["arrivals"][j]))
    ticks=[(now,rows,end) for now,_,_,_,_,rows,end in r["events"] if rows]
    n=len(ticks)
    issued=pre=calls=0
    for (now,rows,end),head,(a,b) in zip(ticks,r["heads"],r["read_events"],strict=True):
        assert now<=head<=end and now-2<=a<=b<=end+2
        issued+=sum(k for _,_,k in rows)
        z=sum(p[:k].count(0) for _,p,k in rows)
        pre+=z
        calls+=int(z>0)
    assert r["rows"]==dict(pre=pre,core=2*issued,head=issued)
    assert r["calls"]==dict(pre=calls,core=2*n,head=n)
    assert 2*(issued+sum(map(sum,d["initial"])))==8*sum(d["work"])+r["stats"].get("waste",0)
    slopes=check(d,r)
    data.update(ms=r["ms"],rep=r["rep"],pace=slopes,
                passed=[j for j,p in enumerate(slopes) if feasible(p,100)],
                gaps=[j for j,x in enumerate(xs) if x["passed"]],
                early=(r["stats"].get("early",0) if r["arm"] in MODES else count),ticks=n,max_tick=max(b-a for a,_,b in ticks),
                old_finish=mean(x["finish"] for x in xs[:8]),
                new_p95=p95([x["finish"] for x in xs[8:]]))
    return data


def audit(path):
    d=json.loads(path.read_text())
    c=d["cfg"]
    length=c["length"]
    assert d["status"]=="ok" and tuple(d["arms"])==ARMS
    assert c["n"]==24 and c["backed"] and c["initial"]==c["cap"]==8 and c["hot"]==2
    assert len(set(d["ids"]))==len(set(d["inputs"]))==48
    assert d["arrivals"]==arrivals(c["seed"],48,8,c["horizon_ms"])
    assert d["work"]==profile(c["seed"],48,8,2,c["pattern"])[1]
    assert checkpoints(c)==(d["stops"],d["committed_only"])
    assert d["initial"]==[([0] if j in d["committed_only"] else p) for j,p in enumerate(d["pre_drop"])]
    for name,digest in d["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest,name
    a=d["allocation"]
    assert a["slots"]==8 and a["rows"]==32 and a["logical"]==9
    assert a["final_band"]==36*length*21120 and a["prefix"]==(132*8+36)*length*21120
    assert a["private"]==10*64*132*21120 and a["extra_tail"]==133*64*21120
    assert d["peak"]>=a["live"]>=a["private"]+a["prefix"]
    groups={name:[] for name in ARMS}
    schedule=[(rep,k) for rep in range(d["repeats"]) for k in (ARMS if rep%2==0 else ARMS[::-1])]
    assert schedule==[(r["rep"],r["arm"]) for r in d["runs"]]
    for r in d["runs"]:
        groups[r["arm"]].append(run(d,r))
    return dict(runs=len(schedule),outputs=len(schedule)*sum(d["work"]),arms=groups)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
