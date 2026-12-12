"""Wall-clock arrivals and bounded slot reuse for live, suspended sessions."""
from collections import Counter
from copy import deepcopy
import random
import time

from frontier import step
from traffic_reserve import MODES as RESERVE,dispatch
from rotation import eligible,plan

SLACK=("slack","srenew","sfull","sany","sanyfull")
RENEW=("renew","fullrenew","anyrenew","srenew","sfull","sany","sanyfull")
TWO=("pairone","two","fulltwo")
PAIR=("duoroot","duo")
KEEP=("keep","fullkeep")
GROUPS=("series","fullseries")+PAIR+KEEP+TWO+RENEW
THIN=("lend","series","keep","pairone","two","renew","anyrenew","srenew","sany")+PAIR
VISITS=("whole","lend")+GROUPS
SCHED=("drain","q8","urgent","boundary","overlap","slack")+VISITS
RESTORE=("page","head2","path")


FIRST=("gate","front","win","all")


def window_pressure(first,queue,now,tick_ms,copy_ms):
    """Only waiting first deliveries. queue contains (id, arrival, root depth).
    Clock budget for a full history = copy_ms, shared with ordinary dispatch.
    At every adjusted deadline allow the last full restore to stop at the root.
    Do not split unless the current root can reduce a deficit on this prefix.
    """
    assert copy_ms>0 and tick_ms>0
    rows=sorted((a+500-(4-d)*tick_ms,j,d) for j,a,d in queue)
    assert all(0<=d<=3 and at<=now for _,at,d in queue)
    best_other=0
    found=False
    for count,(due,j,d) in enumerate(rows,1):
        if j==first:
            assert d==3
            found=True
        else:
            best_other=max(best_other,d)
        if not found or not best_other:
            continue
        # Layer units. Without the split the largest possible final
        # concession is the current R24 root. With it, another request can
        # also start computing before its last bands arrive.
        full=132*count-96
        if full*copy_ms>132*max(0,due-now):
            return True
    return False


def visit_first(j,rs,owners,held,arrivals,now,cfg,guard):
    if guard in ("front","all"):
        return True
    if guard not in ("gate","win"):
        return False
    live=set(owners)|set(held.values())
    queue=[(k,at,rs[k].depths()[0]) for k,at in enumerate(arrivals)
           if k>=cfg["initial"] and at<=now and k not in live and not rs[k].sent]
    return window_pressure(j,queue,now,cfg["tick_ms"],cfg["copy_ms"])


def profile(seed,size,initial,hot,pattern):
    assert 0<=hot<initial<size
    g=random.Random(seed*991+37)
    # Per-request generation caps are known at admission, never the answers.
    work=[g.choice([12,16,20,24]) for _ in range(size)]
    for i in range(hot):
        work[i]=40-4*(i%2)
    times=[0]*initial
    cursor=0
    for j in range(size-initial):
        if pattern=="burst":
            cursor=110+225*(j//5)+7*(j%5)
        elif pattern in ("fast","spaced"):
            cursor+=max(1,round(g.expovariate(1/(48 if pattern=="fast" else 125))))
        else:
            raise ValueError(pattern)
        times.append(cursor)
    return times,work


def checkpoints(cfg):
    """Seeded save points and committed-only subset, independent of arrival times."""
    n=2*cfg["n"]
    initial=cfg["initial"]
    count=cfg.get("committed",0)
    assert 0<=count<=n-initial
    g=random.Random(1897*cfg["seed"]+61)
    w=cfg["warm"]
    steps=[g.randint(4,w) for _ in range(n)] if cfg.get("stagger") else [w]*n
    drop=sorted(random.Random(65537*cfg["seed"]+89).sample(range(initial,n),count))
    return steps,drop


def settings(name):
    """Optional e.g. sany+cap@3/path. Unqualified historical arms are unchanged."""
    label,r=name.split("/")
    family,sep,value=label.partition("@")
    s,plus,guard=family.partition("+")
    if s not in SCHED or r not in RESTORE:
        raise ValueError(name)
    if s in VISITS and r!=('path' if s in RENEW else 'head2'):
        raise ValueError(name)
    if sep:
        if (s not in ("urgent","slack","sany","sanyfull","anyrenew") or r!="path"
                or value not in ("2","3","4","5","6")):
            raise ValueError(name)
    if plus and (not sep or s not in ("sany","sanyfull") or guard not in ("once","tail","cap")+FIRST+RESERVE):
        raise ValueError(name)
    if guard in ("wholecost","needfull") and s!="sanyfull":
        raise ValueError(name)
    q=int(value) if sep else (8 if s=="q8" else 4)
    return s,r,q,guard


def arm(name):
    return settings(name)[:2]


def permit(guard,quantum,used,left):
    # Only short visits are limited. A full restoration remains legal.
    if guard in ("once","cap") and used:
        return False
    if guard in ("tail","cap") and left<=2*quantum:
        return False
    return True


def setup(original,work):
    rs=deepcopy(original)
    for r,w in zip(rs,work,strict=True):
        assert 4<=w and 0<len(r.path)<=4 and r.outputs
        r.limit=len(r.outputs)+w
        r.tied=True
        r.sent=[]
    return rs


def deadline(j,arrivals,rs):
    return (rs[j].sent[-1]+750 if rs[j].sent else arrivals[j]+500)


def waiting_key(j,cfg,mode,times,rs):
    # Latest start time up to a common one-step offset. Estimate only
    # the current root; never use a future correction or actual duration.
    due=deadline(j,times,rs)
    if mode in SLACK:
        due-=(3-rs[j].depths()[0])*cfg["tick_ms"]
    return due,times[j],j


def choose(cfg,mode,rs,times,owners,entry,masks,now,held,quantum):
    # Only released requests are visible. An evicted stream retains the
    # time stamp of its last real output. No access to future admissions.
    live=set(owners)|set(held.values())
    ready=[j for j,t in enumerate(times) if t<=now and j not in live and rs[j].path]
    ready.sort(key=lambda j:waiting_key(j,cfg,mode,times,rs))
    if not ready:
        return [],None
    idle=[i for i,o in enumerate(owners) if masks[i]==15 and (o<0 or not rs[o].path)]
    if idle:
        return list(zip(idle,ready)),None
    if mode=="drain":
        return [],None
    # Bounded early dispatch: one nonempty slot per decision, no burst
    # of victims when a previous swap is still using the copy stream.
    # Count a held slot as unavailable for both transfer methods.
    if mode in TWO+RENEW:
        masks=[m if i not in held else 0 for i,m in enumerate(masks)]
    if masks.count(15)<len(masks)-1:
        return [],None
    b=ready[0]
    candidates=[]
    for i,a in enumerate(owners):
        if a<cfg["hot"] or masks[i]!=15 or not rs[a].path:
            continue
        served=len(rs[a].sent)-entry[i]
        remain=rs[a].limit-len(rs[a].outputs)
        if served<quantum:
            continue
        # Deadline arms also avoid interrupting a stream with only two outputs left.
        if mode!="q8" and remain<=2:
            continue
        candidates.append(i)
    if not candidates:
        return [],None
    if mode=="q8":
        j=max(candidates,key=lambda i:len(rs[owners[i]].sent)-entry[i])
        return [(j,b)],None
    # Constants in milliseconds fixed before the real runs. Allow time
    # for the waiting stream's outstanding root and the queue of copies.
    dt=cfg["tick_ms"]
    transfer=cfg["copy_ms"]
    root=4-rs[b].depths()[0]
    budget=(root+1)*dt+transfer*(len(ready)+len(masks)-masks.count(15))
    if deadline(b,times,rs)>now+budget:
        return [],None
    def rank(i):
        a=owners[i]
        return (deadline(a,times,rs),len(rs[a].sent)-entry[i],-i)
    if mode in ("boundary","overlap"):
        # A root one step from maturity can make a last delivery before
        # eviction. Prefer slots with disjoint long-history bands.
        nearing=[i for i in candidates if rs[owners[i]].depths()[0]==3]
        if nearing:
            i=max(nearing,key=lambda k:(4-len(set(rs[owners[k]].depths())),rank(k)))
            return [],(i,b)
    return [(max(candidates,key=rank),b)],None


def serve(e,tx,rs,cfg,arm_name,arrivals,clock=time.perf_counter,sleep=time.sleep):
    mode,style,quantum,guard=settings(arm_name)
    short=[0]*len(rs)
    cap=cfg["cap"]
    initial=cfg["initial"]
    assert cfg["hot"]<initial<=cap<=e.n and len(arrivals)==len(rs)
    assert arrivals[:initial]==[0]*initial and arrivals==sorted(arrivals)
    owners=list(range(initial))+[-1]*(cap-initial)
    entry=[0]*cap
    held={}
    visits={}
    for i in range(initial):
        assert rs[i].idx==i
    for r in rs[initial:]:
        r.idx=-1
    stats=Counter()
    events=[]
    ticks=[]
    e.reset_stats()
    tx.loan=[3,2] if mode in PAIR+TWO else [3]
    unlocked=sum(1<<k for k in tx.loan) if mode in THIN else 15
    tx.reset()
    origin=clock()
    def ms():
        return 1000*(clock()-origin)
    def may_visit(j):
        p=rs[j].depths()
        if guard in RESERVE:
            return not rs[j].sent and j>=initial and p[0]==3
        if mode in RENEW:
            # Preserve slack ordering. First and later visits share a
            # per-request allowance in the combined policies.
            if not rs[j].sent and guard in FIRST:
                return (j>=initial and p[0]==3 and
                        visit_first(j,rs,owners,held,arrivals,now,cfg,guard))
            if guard in ("front","gate"):
                return False
            left=rs[j].limit-len(rs[j].outputs)
            margin=3*cfg["tick_ms"]+2*cfg["copy_ms"]
            near=deadline(j,arrivals,rs)-now<=margin
            return (p[0]==3 and len(rs[j].sent)>=quantum and left>=3
                    and permit("cap" if guard in FIRST else guard,quantum,short[j],left)
                    and (near or mode in ("anyrenew","sany","sanyfull")))
        return not rs[j].sent and (p[:2]==[3,2] if mode in TWO else p[0]==3)
    def second_due(r):
        # A rejected successor restarts at depth 0 and cannot read the
        # missing bands. Only a surviving R24 root can get a second step.
        return mode in ("two","fulltwo") and len(r.sent)==1 and r.depths()[0]==3
    def switch(i,b,action=None):
        a=owners[i]
        old=rs[a] if a>=0 else None
        new=rs[b]
        assert new.idx==-1 and new.path and arrivals[b]<=ms()
        if old is not None:
            assert old.idx==i and (not old.path or a>=cfg["hot"])
        new.idx=i
        policy="head2" if style=="page" else style
        order=[d for _,d in plan(policy,[new.depths()])]
        if action=="visit":
            assert i not in held and may_visit(b)
            held[i]=a
            visits[i]=1
        if action=="next":
            assert i in held and may_visit(b) and len(old.sent)-entry[i] in ((1,2) if mode in TWO else (1,))
            visits[i]+=1
        if action=="return":
            assert held.pop(i)==b and len(old.sent)-entry[i] in ((1,2) if mode in TWO else (1,))
        if action in ("visit","next"):
            short[b]+=1
        tx.switch(i,a,b,old,new,order,action if mode in THIN else None)
        if old is not None:
            old.idx=-1
        owners[i]=b
        entry[i]=len(new.sent)
    while any(r.path for r in rs):
        masks=tx.masks()
        now=ms()
        immediate=[]
        # A loan reserves no extra physical slot. A's lower bands stay
        # untouched until a decision to restore A or finish moving B.
        for i,a in list(held.items()):
            if second_due(rs[owners[i]]):
                continue
            if len(rs[owners[i]].sent)>entry[i] and masks[i]==unlocked:
                # A can retain lower bands while the loan serves
                # a second or third new user. Never wait for future arrivals.
                candidate=None
                if mode in GROUPS and guard not in RESERVE and visits[i]<3:
                    reserve=4*cfg["tick_ms"]+2*cfg["copy_ms"]
                    if deadline(a,arrivals,rs)-now>=reserve:
                        wait=[j for j,t in enumerate(arrivals) if t<=now and rs[j].path
                              and j not in owners and j not in held.values()]
                        if wait:
                            j=min(wait,key=lambda k:waiting_key(k,cfg,mode,arrivals,rs))
                            if may_visit(j):
                                candidate=j
                if candidate is None and mode in KEEP:
                    # Keep the final guest in place. Its newly committed
                    # token and deep KV must not be reloaded from the host.
                    b=owners[i]
                    assert len(rs[b].sent)==1 and held.pop(i)==a
                    if mode in THIN:
                        tx.promote(i,a,b)
                    immediate.append((i,b,"keep"))
                    continue
                action="return" if candidate is None else "next"
                target=a if candidate is None else candidate
                immediate.append((i,target,action))
                switch(i,target,action)
        if immediate:
            masks=tx.masks()
        if guard in RESERVE:
            choices=dispatch(cfg,guard,rs,arrivals,owners,entry,masks,now,held,quantum)
            pending=None
        else:
            choices,pending=choose(cfg,mode,rs,arrivals,owners,entry,masks,now,held,quantum)
        for i,b in choices:
            a=owners[i]
            if (mode in VISITS and a>=0 and rs[a].path
                    and may_visit(b)):
                immediate.append((i,b,"visit"))
                switch(i,b,"visit")
            else:
                immediate.append((i,b))
                switch(i,b)
        if choices:
            masks=tx.masks()
        early=[]
        if pending is not None and mode=="overlap":
            i,b=pending
            a=owners[i]
            used=set(rs[a].depths())
            if tx.can_offer(a):
                early=[d for d in (3,2,0,1) if d not in used]
                if early:
                    tx.offer(i,a,b,early)
        current=[(i,rs[a]) for i,a in enumerate(owners) if a>=0 and rs[a].path]
        rows=[(i,r.depths(),eligible(r.depths(),masks[i],style)) for i,r in current]
        if held:
            # All two-position arms start from a common readiness test.
            def visit_width(i,p,k):
                if i not in held:
                    return k
                if mode in TWO:
                    if masks[i]&12!=12:
                        return 0
                    r=rs[owners[i]]
                    if not r.sent:
                        assert p[:2]==[3,2] and k>=2
                        return 2
                    return int(second_due(r))
                if len(rs[owners[i]].sent)>entry[i] or (mode in PAIR and masks[i]!=unlocked):
                    return 0
                return min(k,2 if mode=="duo" and p[:2]==[3,2] else 1)
            rows=[(i,p,visit_width(i,p,k)) for i,p,k in rows]
        if not any(k for _,_,k in rows):
            assert pending is None
            if immediate:
                events.append([now,immediate,None,[],masks,[],ms()])
            later=[t for t in arrivals if t>now]
            if masks.count(15)<cap:
                tx.wait()
            elif later:
                sleep(max(0,(min(later)-ms())/1000))
            else:
                raise RuntimeError("no runnable work")
            continue
        # The application-visible time follows CPU verification. Preserve
        # ties among positions emitted by a single verification.
        before=[len(r.sent) for _,r in current]
        stamp=step(e,[r for _,r in current],[k for _,_,k in rows],stats,ms)
        end=ms()
        for (_,r),k in zip(current,before):
            r.sent[k:]=[end]*(len(r.sent)-k)
        events.append([now,immediate,pending,early,masks,rows,end])
        ticks.append(stamp)
        if pending is not None:
            i,b=pending
            assert rs[owners[i]].sent[-1]==end
            switch(i,b)
    assert not held
    tx.finish()
    total=ms()
    return dict(arm=arm_name,ms=total,events=events,heads=ticks,final=owners,
                times=[r.sent for r in rs],tokens=[r.outputs for r in rs],
                transfers=tx.results(),stats=dict(stats),rows=dict(e.counts),calls=dict(e.calls))
