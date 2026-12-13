"""Verify physical layer ownership, complete readout replay and the saved control."""
from collections import Counter,deque
import hashlib
import json
from pathlib import Path
import sys
from statistics import mean

from audit_chain_runtime import update
from audit_rotation import payload
from audit_traffic import p95
from booking import schedule
from suspend_prefix import check,feasible


ARMS=("slots","reserve","final","pair","execute")


def run(d,r):
    assert r["checked"] and r["match"] and r["arm"] in ARMS
    mode=r["arm"]
    at,w=d["arrivals"],d["work"]
    paths=[p[:] for p in d["initial"]]
    tokens=[p[:] for p in d["candidates"]]
    owners=list(range(8))
    admitted=set(owners)
    done=[0]*len(at)
    base=list(map(len,d["base"]))
    unit=d["cfg"]["length"]*21120
    ready=[[0.]*4 for _ in owners]
    moves=deque(r["transfers"])
    copies=deque(r["d2d"])
    pref=deque(r["prefetch"])
    repairs=deque(r["repairs"])
    trace=[]
    active=None
    recovery=0.
    start=0.
    n=lost=host=device=0
    stats=Counter()
    counts=Counter()
    order=[]
    for now,ops,post,offered,masks,rows,end in r["events"]:
        assert start<=now<=end<=r["ms"] and post is None and not offered
        assert recovery<=now+2
        start=end
        q={j for j,a in enumerate(at) if a<=now and j not in admitted}
        assert all(j>=8 for j in q)
        free=[i for i,j in enumerate(owners) if not paths[j] and
              (masks[i]==15 or any(h==i and act in ("enter","reserved","admit") for h,_,act in ops))]
        changes=[]
        eligible=False
        if active:
            i,a,j=active["slot"],active["old"],active["new"]
            assert j in q and owners[i]==a
            if paths[a]==[0]:
                assert active["left"]==2 and done[j]==0
                changes.append([i,j,"cancel"])
                active["cancel"]=now
                if "ready" in active:
                    assert repairs.popleft()==[i,a,j]
                    h,x,y,k,f,down,up,rel,recovery=moves.popleft()
                    assert (h,x,y,k,f,down,up)==(i,a,a,1,False,0,32*unit)
                    assert now-2<=rel<=recovery<=r["ms"]+2 and active["ready"]<=recovery
                    ready[i][1]=recovery
                    host+=up
                active=None
            else:
                assert paths[a] in ([],[3])
                eligible=bool(paths[a] and "ready" in active)
                q.remove(j)
        held=active["slot"] if active else -1
        resident=[(w[j]-done[j],paths[j][0] if paths[j] else 0) for j in owners]
        queue={j:(at[j],paths[j],[]) for j in q}
        assert all(not done[j] for j in q)
        planned,_=schedule(now,resident,queue,d["cfg"],"slots",False)
        if (not free and not changes and not active and mode!="slots" and masks==[15]*8
            and planned and paths[planned[0]][0]==3):
            donors=sorted((w[a]-done[a],a,i) for i,a in enumerate(owners)
                          if (w[a]-done[a],paths[a]) in ((1,[3]),(2,[3,2])))
            if donors:
                left,a,i=donors[0]
                j=planned[0]
                active=dict(slot=i,old=a,new=j,left=left,at=now)
                trace.append(active)
                changes.append([i,j,"bind"])
        if active and mode!="reserve" and "ready" not in active:
            i,a,j=active["slot"],active["old"],active["new"]
            if mode!="final" or paths[a]==[3]:
                assert paths[a] in ([3],[3,2]) and paths[j][0]==3
                b,up,due=pref.popleft()
                assert j==b and up==34*unit+payload(base[b],paths[b])
                assert now-2<=due<=r["ms"]+2
                active.update(ready=due,load=now)
                changes.append([i,j,"load"])
                host+=up
        for i in free:
            a=owners[i]
            assert not paths[a] and w[a]==done[a] and max(ready[i])<=now+2
            if i==held:
                js=active["new"]
                active["full"]=now
                action="admit" if "ready" in active else "reserved"
                if action=="admit":
                    h,b,size=copies.popleft()
                    assert (i,js)==(h,b) and size==34*unit+133*64*21120
                    device+=size
                    assert done[js]==int("early" in active)
                    due=active["ready"]
                active=None
            elif planned:
                js=planned.pop(0)
                action="enter"
            else:
                continue
            changes.append([i,js,action])
            assert js not in admitted and at[js]<=now
            order.append(js)
            admitted.add(js)
            owners[i]=js
            p=paths[js]
            def first_use(k):
                return next((u for u,t in enumerate(p) if t<=k),len(p))
            bands=[0,1,2] if action=="admit" else [0,1,2,3]
            for band in [-1]+sorted(bands,key=first_use):
                h,x,y,k,f,down,up,rel,stop=moves.popleft()
                assert (h,x,y,k,f,down)==(i,a,js,band,False,0)
                assert now-2<=rel<=stop<=r["ms"]+2
                if k>=0:
                    assert up==32*unit
                    ready[i][k]=stop
                elif action=="admit":
                    assert up==2*unit and rel>=due
                    ready[i][3]=stop
                else:
                    assert up==4*unit+payload(base[js],p)
                host+=up
        assert ops==changes
        if not rows:
            continue
        ids,ys=r["observations"][n]
        assert ids==([0] if rows[-1][0]==8 else [])
        assert [i for i,p,k in rows if i<8]==[i for i,b in enumerate(owners) if paths[b]]
        assert 0<sum(k for i,p,k in rows)<=32
        assert now<=r["heads"][n]<=end
        t0,t1=r["read_events"][n]
        assert now-2<=t0<=t1<=end+2
        offset=0
        pre=0
        for i,p,k in rows:
            if i==8:
                assert mode=="execute" and eligible and active and active["ready"]<=now+2
                assert active["left"]==2 and active["load"]<now
                b=active["new"]
                assert not done[b] and k==1 and p[0]==3 and ids==[0]
                active["early"]=end
            else:
                b=owners[i]
                if active and "ready" in active and active["slot"]==i:
                    assert 1 not in p and p in ([3],[3,2])
                assert k==next((t for t,d0 in enumerate(p) if not masks[i]>>d0&1),len(p))
                assert all(ready[i][d0]<=end+2 for d0 in p[:k])
            pre+=sum(x==0 for x in p[:k])
            assert p==paths[b] and tokens[b][0]==r["tokens"][b][base[b]+done[b]-1]
            vals=ys[offset:offset+k]
            assert len(vals)==k
            offset+=k
            z=done[b]
            paths[b],tokens[b],delivered,waste,_=update(tokens[b],p,list(range(k)),vals,z,w[b])
            done[b]+=len(delivered)
            assert r["times"][b][z:done[b]]==[end]*len(delivered)
            assert r["tokens"][b][base[b]+z:base[b]+done[b]]==delivered
            lost+=waste
        assert offset==len(ys)
        stats.update(pre=int(pre>0),core=2,head=1)
        counts.update(pre=pre,core=2*offset,head=offset)
        n+=1
    assert n==len(r["observations"])==len(r["heads"])==len(r["read_events"])
    assert stats==r["calls"] and counts==r["rows"]
    assert r["stats"].get("waste",0)==2*lost
    assert counts["core"]+2*sum(map(sum,d["initial"]))==8*sum(w)+2*lost
    assert not active and not pref and not copies and not moves and not repairs
    assert owners==r["final"] and done==w and not any(paths) and len(admitted)==len(w)==48
    early=sum("early" in x for x in trace)
    assert r["stats"].get("early",0)==early
    expected=sum(132*unit+payload(base[j],d["initial"][j]) for j in range(8,48))
    for x in trace:
        if "ready" in x and "cancel" in x:
            j=x["new"]
            expected+=66*unit+payload(base[j],d["initial"][j])
    assert host==expected
    for j,t in enumerate(r["times"]):
        assert len(t)==w[j] and t==sorted(t) and at[j]<t[0]<=t[-1]<=r["ms"]
        assert r["tokens"][j]==d["reference"][j][:base[j]+w[j]]
        assert r["tokens"][j][:base[j]]==d["base"][j]
    slopes=check(d,r)
    passed=[j for j,p in enumerate(slopes) if feasible(p,100)]
    times=[[t-at[j] for t in r["times"][j]] for j in range(8,48)]
    return dict(arm=mode,rep=r["rep"],trace=trace,admitted=order,ms=r["ms"],passed=passed,
                early=early,ticks=n,host=host,device=device,first=mean(x[0] for x in times),
                third=mean(x[2] for x in times),p95=p95([x[-1] for x in times]),
                resident=mean(t[-1] for t in r["times"][:8]),times=times)


def audit(root):
    d=json.loads((root/"traffic81.json").read_text())
    old=json.loads((root/"traffic79.json").read_text())
    assert d["status"]=="ok" and tuple(d["arms"])==ARMS and d["repeats"]==2
    for key in ("cfg","inputs","origins","ids","initial","pre_drop","work","base",
                "reference","arrivals","committed_only","stops","model","cohort","device","candidates"):
        assert d[key]==old[key],key
    assert {"retiring_bench.py","retiring_runtime.py","retiring_engine.py","retiring_memory.py",
            "booking.py","chain_runtime.py"}<=d["sources"].keys()
    for name,digest in d["sources"].items():
        assert hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest,name
    alloc=d["allocation"]
    unit=21120*d["cfg"]["length"]
    assert alloc["slots"]==8 and alloc["logical"]==9 and alloc["rows"]==32
    assert alloc["prefix"]==(8*132+2)*unit and alloc["final_band"]==2*unit
    assert alloc["private"]==10*132*64*21120 and alloc["extra_tail"]==133*64*21120
    assert [(x["rep"],x["arm"]) for x in d["runs"]]==[(i,k) for i in range(2) for k in ARMS[::1-2*i]]
    rows=[run(d,r) for r in d["runs"]]
    return dict(runs=len(rows),outputs=sum(d["work"])*len(rows),samples=rows)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
