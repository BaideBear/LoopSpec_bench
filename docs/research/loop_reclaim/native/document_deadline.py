"""A forecast conditional on today's active decode chains, with no future inputs."""

TARGET_MS=500
QUANTUM_MS=28
POLICIES=("aging","constant","project","donate")


def width(length,depths,t):
    """Rows in t epochs under an all-matches continuation of this live path.

    At most one new input is born per epoch and each needs four epochs.
    Positions agreeing at their final readout leave the path in order.
    """
    born=min(length,len(depths)+t)
    mature=sum(d+t>=4 for d in depths)+min(length-len(depths),max(0,t-4))
    return born-mature


def required(hist,capacity):
    """Lower bound on rows needed now to meet a given future input deadline.

    Work of the k longest remaining jobs must fit at most k rows per epoch.
    Between changes in job length the deficit is convex in k, so it suffices
    to inspect the four group endpoints. May exceed the available budget.
    """
    need=work=k=0
    for left in (4,3,2,1):
        k+=hist[left]
        work+=left*hist[left]
        if hist[left]:
            need=max(need,work-sum(min(k,b) for b in capacity))
    return need


def allocate_deadline(prompts,streams,counts,cap,elapsed,policy,stats):
    free=cap-sum(counts.values())
    for r in prompts:
        counts[r.idx]=0
    if not prompts:
        return counts
    assert free>0
    work={r.idx:4*len(r.ages)-sum(r.ages) for r in prompts}
    def shortest(r):
        return work[r.idx],r.idx
    def assign(requests,n):
        for r in requests:
            if n<=0:
                break
            extra=min(n,r.pending-counts[r.idx])
            counts[r.idx]+=extra
            n-=extra
    if policy=="aging":
        assign(sorted(prompts,key=lambda r:(0,r.idx) if elapsed-r.arrival>=TARGET_MS/2
                      else (1,*shortest(r))),free)
        return counts
    # Allocate the compulsory part in order of arrival, then use short jobs
    # for any room that can be spared. Each prefix of the queue imposes
    # a necessary aggregate condition. It is not a proof of schedulability.
    history=[0]*5
    future=[]
    protected=0
    for j,r in enumerate(prompts):
        epochs=max(1,int((r.arrival+TARGET_MS-elapsed)/QUANTUM_MS))
        while len(future)<epochs-1:
            t=len(future)+1
            available=free
            if policy!="constant":
                available=cap-sum(width(s.limit-len(s.outputs),[c.depth for c in s.path],t)
                                  for s in streams)
            future.append(available)
        for age in r.ages[r.done:]:
            history[4-age]+=1
        need=min(sum(history),required(history,future))
        if need<=protected:
            continue
        stats["urgent_prefixes"]+=1
        if policy=="donate" and need>free and epochs>1:
            candidates=sorted((s for s in streams if len(s.path)>2 and
                               s.path[-1].depth==0 and counts[s.idx]==len(s.path)),
                              key=lambda s:(-len(s.path),-s.sent[-1],s.idx))
            for s in candidates[:need-free]:
                counts[s.idx]-=1
                free+=1
                stats["loans"]+=1
        # Prefer the older deadlines when summing multiple requests.
        grant=min(need,free)
        assign(prompts[:j+1],grant-protected)
        protected=grant
        if protected==free:
            break
    stats["reserved_rows"]+=protected
    assign(sorted(prompts,key=shortest),free-protected)
    return counts
