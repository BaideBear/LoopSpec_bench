"""Recompute admissions, ownership, payloads, R32 equivalence and latency from raw events."""
from collections import Counter, defaultdict, deque
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean
import json
import sys

from traffic import profile,checkpoints
from audit_rotation import payload


def p95(v):
    return sorted(v)[ceil(.95*len(v))-1]


def paths_by_session(initial,cap,ticks):
    own=list(range(initial))+[-1]*(cap-initial)
    by_request=defaultdict(deque)
    for _,changes,pending,_,_,rows,_ in ticks:
        for i,b,*_ in changes:
            own[i]=b
        for i,p,_ in rows:
            by_request[own[i]].append(p)
        if pending:
            own[pending[0]]=pending[1]
    return by_request


NEED=("need","needfull","solo","needone")
PRIORITY=("pledge","immediate","wholecost")+NEED
RESERVE=("order","eager","reserve","fifo","blind","reservefifo")+PRIORITY


def check_reservation(d,r,now,own,emitted,depth,donor,b,guard):
    cfg=d["cfg"]
    copy,tick=cfg["copy_ms"],cfg["tick_ms"]
    waiting=[j for j,done in enumerate(emitted) if j not in own and 0<done<d["work"][j]]
    assert all(emitted[j]==1 and r["times"][j][0]<=now for j in waiting)
    if guard in NEED:
        # Reconstruct with a sorted list rather than the runtime heap.
        q={j for j,at in enumerate(d["arrivals"]) if at<=now and j not in own and
           emitted[j]<d["work"][j]}
        assert b in q and not (guard=="needone" and waiting)
        frees=[now+(d["work"][j]-emitted[j]+3-depth[j][0][0])*tick for j in own]
        if guard=="solo":
            expected=min(frees)+copy*36/132+tick
        else:
            end=now
            while q:
                z=min(frees)
                frees.remove(z)
                priority=[]
                for j in q:
                    at=d["arrivals"][j]
                    root=depth[j][0][0]
                    if j in waiting:
                        priority.append((-2,r["times"][j][0]+750,j))
                    elif z-at>=1250:
                        priority.append((-1,at,j))
                    else:
                        due=at+500-tick*(4-root)
                        priority.append((1 if z+copy*(132-32*root)/132<=due else 2,due,j))
                j=min(priority)[2]
                q.remove(j)
                root=depth[j][0][0]
                s=max(z,end)
                end=s+copy
                expected=s+copy*(132-32*root)/132+tick*(4-root)
                if j==b:
                    break
                frees.append(max(end,expected+(d["work"][j]-emitted[j]-1)*tick))
        assert expected>d["arrivals"][b]+500
    if guard=="blind":
        assert not waiting
        return
    slots=[]
    for i,j in enumerate(own):
        assert j>=0 and emitted[j]<d["work"][j]
        steps=d["work"][j]-emitted[j]+3-depth[j][0][0]
        slots.append(steps*tick+((2 if guard in ("wholecost","needfull") else 1)*copy+2*tick if i==donor else 0))
    deadlines=[(r["times"][j][0]+750-now,(4-depth[j][0][0])*tick) for j in waiting]
    deadlines.append((750,4*tick))
    assert len(slots)>=len(deadlines)
    clock=2*copy if guard in ("wholecost","needfull") else 2*copy*36/132
    for free,(due,work) in zip(sorted(slots),sorted(deadlines)):
        clock=max(free,clock)+copy
        assert clock+work<=due


def should_split_first(d,own,held,emitted,now,b,guard):
    """Independent counterfactual check by comparing two byte schedules."""
    cfg=d["cfg"]
    if guard in ("all","front"):
        return True
    if guard not in ("win","gate"):
        return False
    waiting=[]
    for j,at in enumerate(d["arrivals"]):
        if j<cfg["initial"] or at>now or emitted[j] or j in own:
            continue
        if any(j==z[0] for z in held.values()):
            continue
        depth=d["initial"][j][0]
        waiting.append((at+500-(4-depth)*cfg["tick_ms"],j,32*depth))
    ordered=sorted(waiting)
    for n in range(1,len(ordered)+1):
        jobs=dict((j,delta) for _,j,delta in ordered[:n])
        if b not in jobs:
            continue
        full=132*n-max(jobs.values())
        split=132*n-jobs.pop(b)-max(jobs.values(),default=0)
        if split<full and full*cfg["copy_ms"]>132*max(0,ordered[n-1][0]-now):
            return True
    return False


def audit_run(d,r):
    cfg=d["cfg"]
    cap,n,hot=cfg["cap"],cfg["initial"],cfg["hot"]
    a,w,t=d["arrivals"],d["work"],r["times"]
    base=list(map(len,d["base"]))
    size=len(a)
    assert r["match"] and r["checked"] and len(r["tokens"])==len(t)==size
    for i,ts in enumerate(t):
        assert len(ts)==w[i] and ts==sorted(ts) and a[i]<ts[0]<=ts[-1]<=r["ms"]
        assert r["tokens"][i]==d["reference"][i][:base[i]+w[i]]
        assert r["tokens"][i][:base[i]]==d["base"][i]
    label,style=r["arm"].split("/")
    family,sep,value=label.partition("@")
    mode,plus,guard=family.partition("+")
    q=int(value) if sep else (8 if mode=="q8" else 4)
    if sep:
        assert style=="path" and 2<=q<=6
        assert mode in ("urgent","slack","sany","sanyfull","anyrenew")
    if plus:
        assert sep and guard in ("once","tail","cap","win","gate","front","all")+RESERVE and mode in ("sany","sanyfull")
    borrowers=Counter()
    depth=paths_by_session(n,cap,r["events"])
    for j,p in enumerate(d["initial"]):
        assert depth[j][0]==p
    own=list(range(n))+[-1]*(cap-n)
    emitted=[0]*size
    entry=[0]*cap
    visible=[15]*cap
    ready=[[0.]*4 for _ in range(cap)]
    unbacked=set() if cfg["backed"] else set(range(n))
    events=deque(r["transfers"])
    last_seen=[None]*size
    for i in range(n):
        last_seen[i]=i
    stats=Counter()
    unit=cfg["length"]*21120
    for pre,post in zip(r["transfers"],r["transfers"][1:]):
        assert pre[-2]<=post[-2] and pre[-1]<=post[-1]
    held={}
    lengths=Counter()
    paired=mode in ("duoroot","duo")
    renew=mode in ("renew","fullrenew","anyrenew","srenew","sfull","sany","sanyfull")
    two=mode in ("pairone","two","fulltwo")
    double=mode in ("two","fulltwo")
    thin=paired or mode in ("lend","series","keep","pairone","two","renew","anyrenew","srenew","sany")
    loan=[3,2] if paired or two else [3]
    def move(i,b,now,at,early,action=None):
        x=own[i]
        if action=="keep":
            assert mode in ("keep","fullkeep") and style=="head2" and not early
            assert b==x and emitted[b]==1 and max(ready[i])<=now+1
            parent,guest=held.pop(i)
            assert guest==b
            stats["kept"]+=1
            if thin:
                # The parent is still the source of the three low bands.
                # B's tail and its newest confirmed token stay on device.
                for k in (2,0,1):
                    j,u,v,h,e,down,up,out,into=events.popleft()
                    assert (i,parent,b,k,False)==(j,u,v,h,e)
                    assert down==32*unit*(parent in unbacked) and up==32*unit
                    assert now-1<=out<=into<=r["ms"]+1
                    stats["up"]+=up
                    stats["down"]+=down
                    ready[i][k]=into
                unbacked.discard(parent)
            return
        assert b not in own and a[b]<=now and emitted[b]<w[b] and b>=hot
        assert max(ready[i])<=now+1 and (b not in unbacked or (action=="return" and thin))
        victim=x>=0 and emitted[x]<w[x]
        if guard in PRIORITY:
            waiting=[j for j in range(size) if a[j]<=now and emitted[j]<w[j] and
                     j not in own and all(j!=z[0] for z in held.values())]
            if action=="visit":
                assert all(now-a[j]<1250 for j in waiting)
            elif not action:
                debt=[(t[j][0],j) for j in waiting if emitted[j]]
                if debt:
                    assert min(debt)[1]==b
        if guard in RESERVE and victim and action!="return":
            assert guard!="order" and action=="visit" and not held
            assert b>=n and emitted[b]==0 and depth[b][0][0]==3
            assert a[b]+500>=now+cfg["copy_ms"]*36/132+cfg["tick_ms"]
            assert t[x][emitted[x]-1]+750>=now+4*cfg["tick_ms"]+2*cfg["copy_ms"]
            stats["first_loans"]+=1
            # Independent recomputation over the actual queue, including
            # post-rejection roots and the same advertised token caps.
            if guard not in ("eager","immediate"):
                check_reservation(d,r,now,own,emitted,depth,i,b,guard)
        if (guard in ("win","gate","front","all") and victim and b>=n and
                not emitted[b] and depth[b][0][0]==3):
            expected=should_split_first(d,own,held,emitted,now,b,guard)
            assert (action in ("visit","next"))==expected
            stats["first_opportunities"]+=1
            stats["first_loans"]+=int(expected)
        if action:
            assert mode in ("whole","lend","series","fullseries","duoroot","duo","keep","fullkeep","pairone","two","fulltwo","renew","fullrenew","anyrenew","srenew","sfull","sany","sanyfull") and style==("path" if renew else "head2") and victim
            assert not early
            if action in ("visit","next"):
                if renew:
                    assert depth[b][0][0]==3
                    if not emitted[b]:
                        assert guard in ("win","gate","front","all")+RESERVE and b>=n
                    else:
                        assert guard not in ("gate","front")
                        assert q<=emitted[b]<=w[b]-3
                        if guard in ("tail","cap","win","all"):
                            assert w[b]-emitted[b]>2*q
                    if guard in ("once","cap","win","gate","front","all"):
                        assert borrowers[b]==0
                    borrowers[b]+=1
                    slack=(t[b][emitted[b]-1]+750 if emitted[b] else a[b]+500)-now
                    near=slack<=3*cfg["tick_ms"]+2*cfg["copy_ms"]
                    assert near or mode in ("anyrenew","sany","sanyfull")
                    stats["near"]+=int(near)
                    stats["on_time"]+=int(t[b][emitted[b]]<=now+slack)
                else:
                    assert not emitted[b]
            if two:
                if action in ("visit","next"):
                    assert depth[b][0][:2]==[3,2] and not emitted[b]
                if action in ("next","return"):
                    # The second delivery must immediately follow the first
                    # unless the candidate was invalidated by verification.
                    assert emitted[x] in ((1,2) if double else (1,))
                    if emitted[x]==2:
                        stats["doubles"]+=1
                    elif double:
                        assert depth[x][0][0]==0
                        stats["rejected"]+=1
            if paired and action in ("next","return"):
                stats["r24_after"]+=int(depth[x][0][0]==3)
            if action=="visit":
                assert i not in held and b not in [a for a,_ in held.values()]
                assert depth[b][0][0]==3
                held[i]=(x,b)
                stats["visits"]+=1
                lengths[i]=1
            elif action=="next":
                assert mode in ("series","fullseries","duoroot","duo","keep","fullkeep","pairone","two","fulltwo","renew","fullrenew","anyrenew","srenew","sfull","sany","sanyfull") and lengths[i]<3 and i in held
                parent,guest=held[i]
                assert guest==x and (two or emitted[x]-entry[i]==1) and depth[b][0][0]==3
                assert b not in [o for o,_ in held.values()]
                assert t[parent][emitted[parent]-1]+750-now>=4*cfg["tick_ms"]+2*cfg["copy_ms"]
                held[i]=(parent,b)
                lengths[i]+=1
                stats["next"]+=1
            else:
                assert mode not in ("keep","fullkeep")
                assert action=="return" and held.pop(i)==(b,x) and (two or emitted[x]-entry[i]==1)
        else:
            assert i not in held and b not in [a for a,_ in held.values()]
        if victim:
            assert mode!="drain" and x>=hot
            if action not in ("return","next"):
                assert emitted[x]-entry[i]>=q
                if sep:
                    assert w[x]-emitted[x]>2
            stats["preempt"]+=1
        if last_seen[b] is not None:
            stats["resumed"]+=1
            stats["migrations"]+=int(last_seen[b]!=i)
        last_seen[b]=i
        before=payload(base[x]+emitted[x],depth[x][0]) if victim else 0
        after=payload(base[b]+emitted[b],depth[b][0])
        spill=victim and x in unbacked
        stats["spill"]+=int(spill)
        if not (action=='visit' and thin):
            unbacked.discard(x)
        order=[3,2,0,1]
        if style=="path":
            path=depth[b][0]
            order=sorted(range(4),key=lambda k:next((z for z,y in enumerate(path) if y<=k),len(path)))
        if action and thin:
            order=loan
        arrivals={}
        for k in early+[-1]+[z for z in order if z not in early]:
            j,u,v,h,e,down,up,out,into=events.popleft()
            assert (i,x,b,k,k in early)==(j,u,v,h,e)
            shared=(4 if k<0 else 32)*unit
            assert down==shared*spill+(before if k<0 else 0)
            assert up==shared+(after if k<0 else 0)
            assert now-1<=out<=into<=r["ms"]+1
            if e:
                stats["early"]+=1
                stats["hidden"]+=int(into<at)
            stats["up"]+=up
            stats["down"]+=down
            arrivals[k]=into
        ready[i]=[max(arrivals.get(k,0),arrivals[-1]) for k in range(4)]
        visible[i]=0
        own[i]=b
        entry[i]=emitted[b]
    prev=0.
    h=0
    for now,changes,pending,early,masks,rows,end in r["events"]:
        assert prev<=now<=end<=r["ms"] and len(masks)==cap
        assert not (changes and pending) and (not early or pending)
        for i,b,*meta in changes:
            move(i,b,now,0,[],*meta)
        assert len(set(o for o in own if o>=0))==sum(o>=0 for o in own)
        for i,mask in enumerate(masks):
            if i in held and thin:
                assert mask in ((0,8,12) if paired or two else (0,8))
            assert 0<=mask<=15 and visible[i]&mask==visible[i]
            for k in range(4):
                if mask>>k&1:
                    assert ready[i][k]<=end+1
        visible=masks[:]
        if rows:
            assert [i for i,_,_ in rows]==[i for i,x in enumerate(own) if x>=0 and emitted[x]<w[x]]
            assert now<=r["heads"][h]<=end
            gpu,published=r["read_events"][h]
            assert now-1<=gpu<=published<=end+1
            h+=1
            stats["pre_calls"]+=int(any(0 in p[:k] for _,p,k in rows))
        for i,p,k in rows:
            x=own[i]
            assert x>=0 and a[x]<=now and p==depth[x].popleft()
            assert p==sorted(p,reverse=True) and 1<=len(p)<=4 and all(0<=dpt<=3 for dpt in p)
            assert emitted[x]+len(p)<=w[x]
            legal=next((u for u,v in enumerate(p) if not (masks[i]>>v&1)),len(p))
            if i in held and two:
                assert held[i][1]==x and emitted[x]<=2
                if not emitted[x]:
                    assert p[:2]==[3,2]
                    legal=2 if masks[i]&12==12 else 0
                    stats["started"]+=int(legal==2)
                elif double and emitted[x]==1 and p[0]==3:
                    assert legal>=1 and t[x][0]==prev
                    legal=1
                else:
                    legal=0
            elif i in held:
                assert held[i][1]==x and 0<=emitted[x]-entry[i]<=1
                ready_pair=paired and masks[i]==12 and not emitted[x] and p[:2]==[3,2]
                stats["opportunities"]+=int(ready_pair)
                stats["advanced"]+=int(k==2)
                if emitted[x]>entry[i] or (paired and masks[i]!=12):
                    legal=0
                else:
                    legal=min(2 if mode=="duo" and ready_pair else 1,legal)
            assert k==(0 if style=="page" and masks[i]!=15 else legal)
            num=0
            while emitted[x]<w[x] and t[x][emitted[x]]==end:
                emitted[x]+=1
                num+=1
            assert int(3 in p[:k])<=num<=p[:k].count(3)
            if not k:
                assert depth[x][0]==p
            if pending and i==pending[0]:
                assert mode in ("boundary","overlap") and p[0]==3 and k==len(p) and num
                assert x>=hot and masks[i]==15 and emitted[x]-entry[i]-num>=4
                expected=[v for v in [3,2,0,1] if v not in p] if mode=="overlap" and x not in unbacked else []
                assert early==expected
            stats["pre_rows"]+=p[:k].count(0)
            stats["issued"]+=k
            stats["partial_rows"]+=k*int(masks[i]!=15)
        if pending:
            move(*pending,now,gpu,early)
        prev=end
    assert not events and own==r["final"] and emitted==w and not any(depth.values())
    assert h==len(r["heads"])==len(r["read_events"])
    assert r["rows"]==dict(pre=stats["pre_rows"],core=2*stats["issued"],head=stats["issued"])
    assert r["calls"]==dict(pre=stats["pre_calls"],core=2*h,head=h)
    assert 2*(stats["issued"]+sum(map(sum,d["initial"])))==8*sum(w)+r["stats"].get("waste",0)
    assert stats["resumed"]==stats["preempt"]
    assert not held
    saved=((4-len(loan))*(2*(stats["visits"]-stats["kept"])+stats["next"]) if thin else 0)
    assert len(r["transfers"])==5*(size-n+stats["resumed"])-saved
    first=[v[0]-s for s,v in zip(a,t)]
    pauses=[max(y-x for x,y in zip(v,v[1:])) for v in t]
    finish=[v[-1]-s for s,v in zip(a,t)]
    rate=1000/r["ms"]
    result=dict(ms=r["ms"],ticks=h,req_s=size*rate,tok_s=sum(w)*rate,
                first=mean(first),new_first=mean(first[n:]),first95=p95(first),
                mean_finish=mean(finish),p95_finish=p95(finish),hot=mean(finish[:hot]),
                mean_max_gap=mean(pauses),worst_gap=max(pauses),
                max_pause=mean(map(max,zip(first,pauses))),
                wire_GB=(stats["up"]+stats["down"])/1e9,
                GB_s=(stats["up"]+stats["down"])/1e9*rate,
                publish_max=max(y-x for x,y in r["read_events"]))
    for k in ("preempt","migrations","spill","early","hidden","partial_rows","up","down"):
        result[k]=stats[k]
    if mode in ("whole","lend"):
        result.update(visits=stats["visits"],omitted_bands=saved)
    if mode in ("series","fullseries","duoroot","duo","keep","fullkeep","pairone","two","fulltwo","renew","fullrenew","anyrenew","srenew","sfull","sany","sanyfull"):
        result.update(visits=stats["visits"],extra=stats["next"],omitted_bands=saved)
    if mode in ("keep","fullkeep"):
        assert stats["visits"]==stats["kept"]
        result["kept"]=stats["kept"]
    if sep:
        assert sum(borrowers.values())==stats["visits"]+stats["next"]
        result.update(quantum=q,borrowers=len(borrowers),
                      repeat_visits=sum(max(0,v-1) for v in borrowers.values()),
                      max_visits=max(borrowers.values(),default=0))
    if guard in RESERVE:
        assert stats["first_loans"]==stats["visits"] and not stats["next"]
        result["first_loans"]=stats["first_loans"]
    if guard in ("win","gate","front","all"):
        result.update(first_opportunities=stats["first_opportunities"],
                      first_loans=stats["first_loans"])
    if renew:
        result.update(near=stats["near"],on_time=stats["on_time"])
    if two:
        assert stats["started"]==stats["visits"]+stats["next"]
        assert stats["doubles"]+stats["rejected"]==(stats["started"] if double else 0)
        for k in ("started","doubles","rejected"):
            result[k]=stats[k]
    if paired:
        assert stats["advanced"]==(stats["opportunities"] if mode=="duo" else 0)
        for k in ("opportunities","advanced","r24_after"):
            result[k]=stats[k]
    for ff,gap in product((200,300,500),(500,750,1000)):
        ok=[i for i in range(size) if first[i]<=ff and pauses[i]<=gap]
        key=f"{ff}_{gap}"
        result["count_"+key]=len(ok)
        result["good_"+key]=len(ok)*rate
        result["tokens_"+key]=sum(w[i] for i in ok)*rate
    return result


def audit(path):
    d=json.loads(path.read_text())
    c=d["cfg"]
    n=2*c["n"]
    assert d["status"]=="ok" and len(set(d["inputs"]))==len(set(d["ids"]))==n
    arrivals,work=profile(c["seed"],n,c["initial"],c["hot"],c["pattern"])
    if "horizon_ms" in c:
        from horizon import arrivals as timed_arrivals
        assert n==48 and c["initial"]==c["cap"]==8 and c["pattern"]=="fast"
        arrivals=timed_arrivals(c["seed"],n,c["initial"],c["horizon_ms"])
    assert arrivals==d["arrivals"] and work==d["work"]
    if "stagger" in c:
        stops,drop=checkpoints(c)
        assert d["stops"]==stops and d["committed_only"]==drop
        assert len(d["pre_drop"])==n
        for i,p in enumerate(d["pre_drop"]):
            assert p and p==sorted(p,reverse=True) and 0<=p[-1]<=p[0]<=3
            assert 1<=len(d["base"][i])<=stops[i]-3
            assert d["initial"][i]==([0] if i in drop else p)
    if "allocation" in d:
        mem=d["allocation"]
        slots=mem["slots"]
        assert c["cap"]<=slots and slots*mem["banks"]==n
        assert mem["rows"]==slots*4
        assert mem["prefix"]==slots*132*c["length"]*21120
        assert mem["private"]==(slots+1)*64*132*21120
        assert mem["host_prefix"]==n*132*c["length"]*21120
        assert mem["host_spill"]==c["initial"]*132*c["length"]*21120
        assert mem["prefix"]+mem["private"]<=mem["live"]<=d["peak"]
        assert mem["reserved"]>=mem["live"]
    expected=set(product(range(d["repeats"]),d["arms"]))
    groups=defaultdict(list)
    for row in d["runs"]:
        expected.remove((row["rep"],row["arm"]))
        groups[row["arm"]].append(audit_run(d,row))
    assert not expected
    return dict(outputs=len(d["runs"])*sum(d["work"]),runs=len(d["runs"]),
                swaps=sum(sum(x[3]==-1 for x in r["transfers"]) for r in d["runs"]),
                means={arm:{k:round(mean(r[k] for r in rows),5) for k in rows[0]}
                       for arm,rows in groups.items()},per_run=groups)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
