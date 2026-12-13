"""Reconstruct every proposal, depth, deadline, transfer, handoff and R32 decision."""
from collections import Counter,deque
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

from audit_rolling import proposal
from audit_rotation import payload
from audit_traffic import p95
from continuation_report import metric
from horizon import arrivals
from suspend_prefix import check,feasible
from traffic import checkpoints,profile

ARMS=("fifo_full","fifo_one","fifo_serial","fifo_first","fifo_sweep",
      "one","serial","first","sweep")


def group(method,depths,sent,limit):
    last=limit-sent
    if method in ("serial","one") or (method=="first" and sent==0):
        last=1
    assert 1<=last<=len(depths)
    band=min(depths[:last])
    return band,list(range(depths.index(band),last))


def update(tokens,p,which,ys,done,work):
    # Rebuild proposals using only prior inputs and recorded readouts.
    p=p[:]
    tokens=tokens[:]
    for h in which:
        assert 0<=h<len(p) and p[h]<4 and all(x>p[h] for x in p[:h])
        p[h]+=1
    emitted=[]
    lost=0
    rejected=False
    if ys:
        assert which==list(range(len(ys)))
    for i,y in enumerate(ys):
        if p[i]==4:
            assert i==len(emitted)
            emitted.append(y)
        if i+1<len(p) and y==tokens[i+1]:
            continue
        if i+1<len(p):
            rejected=True
            lost=sum(p[i+1:])
            del tokens[i+1:]
            del p[i+1:]
        if done+len(p)<work and len(p)-len(emitted)<4:
            tokens.append(y)
            p.append(0)
        break
    h=len(emitted)
    p,tokens=p[h:],tokens[h:]
    assert len(p)<=4 and p==sorted(p,reverse=True) and all(0<=x<4 for x in p)
    assert bool(p)==(done+h<work)
    return p,tokens,emitted,lost,rejected


def run(d,r,control=None):
    assert r["match"] and r["checked"]
    mode=r["arm"]
    fifo=mode.startswith("fifo_")
    method=mode.removeprefix("fifo_")
    if control is not None:
        method=control.method
    limit=0
    shapes=Counter()
    lost=0
    admission=[]
    depth=[p[:] for p in d["initial"]]
    tokens=[v[:] for v in d["candidates"]]
    assert len(tokens)==len(depth)==48
    for p,x,u in zip(depth,tokens,d["base"],strict=True):
        assert p==sorted(set(p),reverse=True) and len(p)==len(x) and x[0]==u[-1]
    tick=0
    c=d["cfg"]
    a,w,t=d["arrivals"],d["work"],r["times"]
    base=list(map(len,d["base"]))
    unit=c["length"]*21120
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
            if fifo:
                return a[j],j
            if done[j]:
                return -2,t[j][0]+750,j
            if j==win:
                return -1.5,0,j
            if now-a[j]>=1250:
                return -1,a[j],j
            z=depth[j][0]
            last=a[j]+500-(4-z)*c["tick_ms"]
            return 1+int(now+c["copy_ms"]*(132-32*z)/132>last),last,j
        order=sorted(q,key=key)
        if control is not None:
            order,planned=control.step(now,owners,q,depth,done,win,masks,changes)
        for i,b,act in changes:
            assert b in q and b>=8 and a[b]<=now
            p=depth[b]
            if i==8:
                assert act in ("select","reload")
                if act=="select":
                    assert masks==[15]*8 and all(done[j]<w[j] for j in owners)
                    assert b not in staged and not done[b] and len(changes)==1
                    assert method!="full"
                    if control is not None:
                        assert win is None and planned["job"]==b
                    elif fifo:
                        assert b==min(q,key=lambda j:(a[j],j)) and win is None
                    else:
                        assert b==proposal(c,a,w,done,[[p] for p in depth],owners,full,now,dict(r,arm="guarded"))
                    if win is not None:
                        j,size,begin,stop=out.popleft()
                        assert j==win and 1<=done[j]<=limit and begin>=due
                        assert now-2<=begin<=stop<=r["ms"]+2
                        assert size==payload(base[j]+done[j],depth[j])
                        saved[j]=(size,stop)
                        host+=size
                    win=b
                    limit=1 if method=="one" else min(3,len(p))
                    if control is not None:
                        limit=planned["count"]
                    staged[b]=dict(at=now,start=p[0],loaded=[],ran=[],early=0,
                                   groups=[],rejected=False,selected=p[:],guest_rows=0)
                else:
                    assert win==b and done[b]<limit and due<=now+2
                expected,_=group(method,p,done[b],limit)
                assert act=="select" or band!=expected
                j,band,first,size,begin,due=turns.popleft()
                assert j==win and first==(act=="select") and band==expected
                assert now-2<=begin<=due<=r["ms"]+2
                assert size==(36*unit+payload(base[j],p) if first else 32*unit)
                if first and saved:
                    assert max(stop for _,stop in saved.values())<=begin
                host+=size
                staged[b]["loaded"].append(band)
                continue
            assert b==order.pop(0)
            admission.append(b)
            old=owners[i]
            assert done[old]==w[old] and max(ready[i])<=now+2
            assert act==("promote" if b==win else "resume" if done[b] else "enter")
            keep=None
            if b in staged:
                staged[b]["full"]=now
                staged[b]["promoted_path"]=p[:]
                staged[b]["ties"]=len(set(p))<len(p)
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
            assert band==group(method,depth[win],done[win],limit)[0]
        if not rows:
            continue
        ids,pred=r["observations"][tick]
        assert bool(ids)==any(i==8 for i,p,k in rows)
        assert now<=r["heads"][tick]<=end
        ra,rb=r["read_events"][tick]
        assert now-2<=ra<=rb<=end+2
        pos=pre=0
        for i,p,k in rows:
            j=win if i==8 else owners[i]
            assert j is not None and depth[j]==p
            assert tokens[j][0]==r["tokens"][j][base[j]+done[j]-1]
            if i==8:
                assert done[j]<limit and due<=now+2
                assert (band,ids)==group(method,p,done[j],limit)
                assert k==len(ids)
                chosen=ids
                heads=k if band==3 else 0
                item=staged[j]
                item["ran"].append(band)
                item["guest_rows"]+=k
                item.setdefault("positions",[]).append(ids)
                steps+=1
            else:
                assert k==next((z for z,x in enumerate(p) if not masks[i]>>x&1),len(p))
                assert all(ready[i][x]<=end+2 for x in p[:k])
                chosen=list(range(k))
                heads=k
            pre+=sum(p[u]==0 for u in chosen)
            ys=pred[pos:pos+heads]
            assert len(ys)==heads
            pos+=heads
            nxt,x,emitted,waste,rejected=update(tokens[j],p,chosen,ys,done[j],w[j])
            lost+=waste
            z=done[j]
            size=len(emitted)
            assert emitted==r["tokens"][j][base[j]+z:base[j]+z+size]
            assert t[j][z:z+size]==[end]*size
            done[j]+=size
            assert done[j]==w[j] or t[j][done[j]]>end
            depth[j]=nxt
            tokens[j]=x
            if i==8:
                if heads:
                    item["groups"].append([tick,heads,size])
                item["early"]+=size
                assert done[j]<=limit
                if rejected:
                    limit=done[j]
                    item["rejected"]=True
        assert pos==len(pred) and 0<pos<=width
        shapes.update(core=2*width,pre=pre,head=pos,pre_calls=int(pre>0))
        tick+=1
    assert tick==len(r["heads"])==len(r["observations"])==len(r["read_events"])
    assert r["calls"]==dict(pre=shapes["pre_calls"],core=2*tick,head=tick)
    assert r["rows"]=={k:shapes[k] for k in ("pre","core","head")}
    assert lost*2==r["stats"].get("waste",0)
    assert shapes["core"]+2*sum(map(sum,d["initial"]))==8*sum(w)+2*lost
    if fifo:
        assert admission==sorted(range(8,len(w)),key=lambda j:(a[j],j))
    assert all("full" in v for v in staged.values())
    assert not moves and not turns and not out and not d2d and win is None
    assert done==w and owners==r["final"] and len(full)==len(w) and not any(depth) and not any(tokens)
    assert len(saved)==r["stats"].get("rotations",0)
    assert steps==r["stats"].get("window_steps",0)
    assert sum(x["early"] for x in staged.values())==r["stats"].get("early",0)
    base_bytes=sum(132*unit+payload(base[j],d["initial"][j]) for j in range(8,len(w)))
    reloads=sum(len(x["loaded"])-1 for x in staged.values())
    assert host==base_bytes+32*unit*reloads+36*unit*len(saved)+2*sum(size for size,_ in saved.values())
    data=dict(host=host,device=device,detail=staged,reloads=reloads,steps=steps,order=admission)
    assert len(d["work"])==len(r["times"])==len(r["tokens"])
    xs=[]
    for j,(ts,tokens) in enumerate(zip(r["times"],r["tokens"],strict=True)):
        base=d["base"][j]
        assert ts==sorted(ts) and d["arrivals"][j]<ts[0]<=ts[-1]<=r["ms"]
        assert len(ts)==d["work"][j] and len(tokens)==len(base)+len(ts)
        assert tokens==d["reference"][j][:len(tokens)] and tokens[:len(base)]==base
        xs.append(metric(ts,d["arrivals"][j]))
    ticks=[(now,rows,end) for now,_,_,_,_,rows,end in r["events"] if rows]
    slopes=check(d,r)
    data.update(ms=r["ms"],rep=r["rep"],pace=slopes,
                passed=[j for j,p in enumerate(slopes) if feasible(p,100)],
                gaps=[j for j,x in enumerate(xs) if x["passed"]],
                early=(r["stats"].get("early",0)),ticks=tick,max_tick=max(b-a for a,_,b in ticks),
                old_finish=mean(x["finish"] for x in xs[:8]),
                new_p95=p95([x["finish"] for x in xs[8:]]))
    return data


def audit(path,arms=ARMS,runner=run,required=("chain_bench.py",)):
    d=json.loads(path.read_text())
    c=d["cfg"]
    length=c["length"]
    assert d["status"]=="ok" and tuple(d["arms"])==arms
    assert c["n"]==24 and c["backed"] and c["initial"]==c["cap"]==8 and c["hot"]==2
    assert len(set(d["ids"]))==len(set(d["inputs"]))==48
    assert d["arrivals"]==arrivals(c["seed"],48,8,c["horizon_ms"])
    assert d["work"]==profile(c["seed"],48,8,2,c["pattern"])[1]
    assert checkpoints(c)==(d["stops"],d["committed_only"])
    assert d["initial"]==[([0] if j in d["committed_only"] else p) for j,p in enumerate(d["pre_drop"])]
    assert {*required,"chain_runtime.py","chain_memory.py","window_engine.py"}<=d["sources"].keys()
    for name,digest in d["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest,name
    a=d["allocation"]
    assert a["slots"]==8 and a["rows"]==32 and a["logical"]==9
    assert a["final_band"]==36*length*21120 and a["prefix"]==(132*8+36)*length*21120
    assert a["private"]==10*64*132*21120 and a["extra_tail"]==133*64*21120
    assert d["peak"]>=a["live"]>=a["private"]+a["prefix"]
    groups={name:[] for name in arms}
    schedule=[(rep,k) for rep in range(d["repeats"]) for k in (arms if rep%2==0 else arms[::-1])]
    assert schedule==[(r["rep"],r["arm"]) for r in d["runs"]]
    for r in d["runs"]:
        groups[r["arm"]].append(runner(d,r))
    return dict(runs=len(schedule),outputs=len(schedule)*sum(d["work"]),arms=groups)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
