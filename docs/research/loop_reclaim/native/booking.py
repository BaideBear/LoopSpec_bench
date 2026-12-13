"""Predict one opening per resident and trade saved loop positions for time.

Everything in this module is a pure function of arrived jobs and visible state.
No token IDs, reference outputs, future arrivals, or actual end times are inputs.
"""
ARMS=("one","slots","nearest","limited","individual","joint","eager")


def releases(now,resident,dt,copy):
    # One forecast vacancy per real slot, serialized on the single H2D link.
    starts=[]
    for t in sorted(now+(left+3-depth)*dt if left else now for left,depth in resident):
        starts.append(max(t,starts[-1]+copy) if starts else t)
    return starts


def latest(at,p,count,dt,copy):
    # The next unconfirmed position still needs its *own* loop bands.
    # If no descendant is known yet, it must start at zero.
    d=p[0] if p else 0
    return at+500+100*count-(4-d)*dt-copy*(132-32*d)/132


def assign(times,at,due):
    pending=set(at)
    order=[]
    met={}
    for t in times:
        if not pending:
            break
        def rank(j):
            if t-at[j]>=1250:
                return 0,at[j],j
            if t<=due[j]:
                return 1,due[j],j
            return 2,at[j],j
        j=min(pending,key=rank)
        pending.remove(j)
        order.append(j)
        if t<=due[j]:
            met[j]=t
    return order,met


def schedule(now,resident,queue,cfg,mode,allow):
    """Return full-slot order and an optional, interruptible scratch plan.

    queue[j] = (arrival, unverified depths, visible timestamps).
    At every real opening we discard the projection and replan from progress.
    A single outstanding scratch job can wait for its new deadline.
    """
    assert mode in ARMS[1:]
    dt,copy=cfg["tick_ms"],cfg["copy_ms"]
    times=releases(now,resident,dt,copy)
    at={j:r[0] for j,r in queue.items()}
    due={j:latest(a,p,len(sent),dt,copy)
         if all(t<=a+500+100*i for i,t in enumerate(sent)) else -1.
         for j,(a,p,sent) in queue.items()}
    order,met=assign(times,at,due)
    if not allow or mode=="slots" or any(now-a>=1250 for a in at.values()):
        return order,None
    assert all(left for left,_ in resident)
    assert all(not sent for a,p,sent in queue.values())
    plans=[]
    for j,(a,p,_) in queue.items():
        maximum=min(len(p),3)
        if mode in ("nearest","limited"):
            maximum=1
        for k in range(1,maximum+1):
            # Ascending loop order, allowing one regular tick for each copy.
            finish=now+(4-p[k-1])*(dt+max(dt,36*copy/132))
            if finish>a+500:
                break
            new=latest(a,p[k:],k,dt,copy)
            if mode=="nearest":
                # Earliest arrival with enough time to complete one root.
                score=(a,j)
                _,after=assign(times,at,{**due,j:new})
            else:
                _,after=assign(times,at,{**due,j:new})
                if mode=="eager":
                    score=(a,-k,j)
                else:
                    if j not in after or after[j]<finish or len(after)<=len(met):
                        continue
                    score=(-len(after),k,after[j],a,j)
            plans.append((score,dict(job=j,count=k,at=now,before=len(met),after=len(after),
                                     finish=finish,opening=after.get(j),latest=new)))
    return order,min(plans,key=lambda t:t[0])[1] if plans else None
