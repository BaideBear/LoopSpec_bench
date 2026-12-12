"""Finite continuous batching with independently clocked recurrence and slot reuse.

Each quantum advances the selected positions by eight loops. A request may
retain more KV and latent states than it will execute in the next quantum.
Only a left prefix of its unfinished inputs or decode path is advanced.
"""
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter, sleep


@dataclass
class Node:
    token: int
    depth: int = 0  # completed groups of eight loops
    held: bool = False


@dataclass
class Request:
    idx: int
    prompt: list
    limit: int
    arrival: float
    slot: int = -1
    admit: float = -1.
    done: int = 0
    frontier: int = 0
    ages: list = field(default_factory=list)
    path: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    sent: list = field(default_factory=list)

    def __post_init__(self):
        self.ages=[0]*len(self.prompt)
        assert self.prompt and self.limit>=2

    @property
    def pending(self):
        return len(self.prompt)-self.done


POLICIES=("all","trim","chunk16","chunk32","wave","two","one","evict","reserve8","reserve16",
          "pinned","compact","balance","balance2","balance1")


def positions(ages,done,n,balance):
    """Equal-depth ties always go to the left. Return in causal order."""
    if not balance or n==len(ages)-done or not n:
        return range(done,done+n)
    # Rows with the fewest completed groups are farthest from the output.
    # Any predecessor outside this selection has already written the KV
    # required for this group. A selected predecessor is in the same batch.
    return sorted(sorted(range(done,len(ages)),key=ages.__getitem__)[:n])


def allocate(live, cap, policy, stats):
    """Choose counts of contiguous unfinished positions. No future arrivals."""
    assert policy in POLICIES and 0<len(live)<=cap
    prompts=[r for r in live if r.pending]
    streams=[r for r in live if not r.pending]
    counts={r.idx:len(r.path) for r in streams}
    demand=sum(counts.values())
    remaining=sum(r.pending for r in prompts)
    if policy.startswith("chunk"):
        # Whole chunks keep advancing until all their positions reach R32.
        # Total inflight prefill rows are limited across the batch.
        spare=int(policy[5:])-sum(r.frontier-r.done for r in prompts)
        for r in prompts:
            size=r.frontier-r.done
            if not size:
                size=min(spare,r.pending)
                spare-=size
            counts[r.idx]=size
        return counts
    if policy=="pinned":
        # Fill with variable-sized whole chunks, never stall an admitted chunk.
        # If current decode demand has grown, the batch can use a second graph.
        free=max(0,cap-demand-sum(r.frontier-r.done for r in prompts))
        for r in prompts:
            busy=r.frontier-r.done
            counts[r.idx]=busy or min(r.pending,free)
            if not busy:
                free-=counts[r.idx]
        return counts
    if policy=="all":
        counts.update({r.idx:r.pending for r in prompts})
        return counts
    if policy=="trim":
        # All known prompt rows are immediately admitted. Drop excess leaves
        # only when they would add a graph beyond mandatory input + roots.
        minimum=remaining+len(streams)
        budget=((minimum+cap-1)//cap)*cap-remaining
    elif policy in ("wave","balance","compact"):
        budget=demand
    elif policy in ("one","two","evict","balance1","balance2"):
        protect=1 if policy in ("one","balance1") else 2
        minimum=sum(min(protect,len(r.path)) for r in streams)
        budget=max(minimum,cap-remaining)
    else:
        budget=max(len(streams),cap-min(int(policy[7:]),remaining))
    assert budget>=len(streams)
    if demand>budget:
        if policy=="trim":
            while demand>budget:
                r=min((r for r in streams if counts[r.idx]>1),
                      key=lambda r:(r.path[counts[r.idx]-1].depth,r.idx))
                counts[r.idx]-=1
                demand-=1
        else:
            # Keep the nearest successors first. Ties prefer more advanced
            # descendants, then the request waiting longer for its next output.
            counts={r.idx:1 for r in streams}
            choices=sorted((i,-c.depth,r.sent[-1],r.idx)
                           for r in streams for i,c in enumerate(r.path) if i)
            for i,_,_,idx in choices[:budget-len(streams)]:
                assert counts[idx]==i
                counts[idx]+=1
    if policy in ("trim","evict"):
        for r in streams:
            removed=r.path[counts[r.idx]:]
            stats["evicted"]+=len(removed)
            invalidate(removed,stats)
            del r.path[counts[r.idx]:]
    free=remaining if policy=="trim" else cap-sum(counts.values())
    for r in prompts:
        eligible=(r.frontier-r.done or r.pending) if policy=="compact" else r.pending
        size=min(eligible,free)
        counts[r.idx]=size
        free-=size
    return counts


def invalidate(nodes,stats):
    stats["rejected"]+=len(nodes)
    stats["waste"]+=sum(c.depth for c in nodes)
    stats["unstarted"]+=sum(c.depth==0 for c in nodes)
    stats["lost_held"]+=sum(c.held for c in nodes)


def advance_decode(r, n, predictions, now, stats):
    """Consume outputs left to right. A change invalidates its entire suffix."""
    assert len(predictions)==n and n>=1
    path=r.path
    for c in path[:n]:
        c.depth+=1
    for i,(c,pred) in enumerate(zip(path[:n],predictions,strict=True)):
        if c.depth==4:
            assert i==0
            r.outputs.append(pred)
            r.sent.append(now)
            if len(r.outputs)==r.limit:
                assert len(path)==1
                r.path=[]
                return
        if i+1<len(path):
            if path[i+1].token==pred:
                if i==0 and c.depth==4:
                    stats["accepted"]+=1
                    stats["accepted_held"]+=int(path[1].held)
                continue
            stats["miss" if c.depth==4 else "corrected"]+=1
            invalidate(path[i+1:],stats)
            del path[i+1:]
        # A committed root may produce the next required input. All other
        # expansions count as guesses, including intermediate corrections.
        if c.depth==4 or len(r.outputs)+len(path)-int(path[0].depth==4)<r.limit:
            path.append(Node(pred))
            stats["proposed"]+=int(c.depth!=4)
        break
    if path[0].depth==4:
        path.pop(0)
    assert 1<=len(path)<=4
    assert len(r.outputs)+len(path)<=r.limit
    assert all(a.depth>b.depth for a,b in zip(path,path[1:]))


def submit(engine, stage, rows):
    results=[]
    for start in range(0,len(rows),engine.n*engine.width):
        out=engine.run(stage,rows[start:start+engine.n*engine.width])
        if stage=="head":
            results.extend(out)
    return results


def serve(engine, arrivals, limits, policy, *, slots=None, sync=lambda:None,
          clock=perf_counter, wait=sleep):
    prompts=engine.batch.suffixes
    slots=slots or engine.n
    assert 1<=slots<=engine.n and engine.width==4 and engine.streaming
    assert len(arrivals)==len(limits)==len(prompts) and arrivals[0]==0
    assert sorted(arrivals)==arrivals
    assert all(len(p)+k-1<=engine.tail for p,k in zip(prompts,limits))
    queue=[Request(i,s,limits[i],arrivals[i]) for i,s in enumerate(prompts)]
    free=list(reversed(range(slots)))
    cap=engine.n*engine.width
    live=[]
    next_id=0
    stats=Counter()
    log=[]
    engine.reset_stats()
    engine.split=False
    sync()
    start=clock()
    while live or next_id<len(queue):
        elapsed=1000*(clock()-start)
        if not live and queue[next_id].arrival>elapsed:
            wait((queue[next_id].arrival-elapsed)/1000)
            continue
        binding={}
        while next_id<len(queue) and queue[next_id].arrival<=elapsed and free:
            r=queue[next_id]
            r.slot=free.pop()
            r.admit=elapsed
            binding[r.slot]=r.idx
            live.append(r)
            next_id+=1
        if binding:
            engine.bind(binding)
        assert live and len(live)+len(free)==slots
        counts=allocate(live,cap,policy,stats)
        pre,core,head=[],[],[]
        selected={}
        n_prompt=n_decode=stalled=0
        for r in live:
            n=counts[r.idx]
            if r.pending:
                assert 0<=n<=r.pending
                n_prompt+=n
                before=r.frontier
                indices=positions(r.ages,r.done,n,policy.startswith("balance"))
                selected[r.idx]=indices
                if n and indices[-1]>=r.done+n:
                    stats["rebalance"]+=1
                for j in indices:
                    age=r.ages[j]
                    if not age:
                        assert j==r.frontier
                        r.frontier+=1
                        pre.append((r.slot,j+1,r.prompt[j],0))
                    core.append((r.slot,j+1,r.prompt[j],2+age*32))
                    if age==3:
                        head.append((r.slot,j+1,r.prompt[j],130))
                if before>r.done and r.frontier>before:
                    stats["overlap_chunks"]+=1
                stats["prompt_pauses"]+=before-r.done-(n-(r.frontier-before))
                continue
            assert 0<n<=len(r.path)
            n_decode+=n
            for i,c in enumerate(r.path):
                if i>=n:
                    stalled+=1
                    if c.depth:
                        stats["held_quantum"]+=1
                        c.held=True
                    continue
                pos=len(r.prompt)+len(r.outputs)+i
                if not c.depth:
                    pre.append((r.slot,pos,c.token,0))
                core.append((r.slot,pos,c.token,2+c.depth*32))
                head.append((r.slot,pos,c.token,130))
        assert n_prompt+n_decode==len(core)>0
        if policy not in ("all","trim","chunk16","chunk32","pinned"):
            assert len(core)<=cap
        submit(engine,"pre",pre)
        submit(engine,"core",core)
        submit(engine,"core",[(i,l,t,d+16) for i,l,t,d in core])
        predictions=submit(engine,"head",head)
        sync()
        now=1000*(clock()-start)
        cursor=0
        continuing=[]
        sent=0
        for r in live:
            n=counts[r.idx]
            before=len(r.outputs)
            if r.pending:
                for j in selected[r.idx]:
                    r.ages[j]+=1
                    if r.ages[j]==4:
                        assert j==r.done
                        r.done+=1
                        cursor+=1
                if not r.pending:
                    token=predictions[cursor-1]
                    r.outputs.append(token)
                    r.sent.append(now)
                    r.path=[Node(token)]
            else:
                advance_decode(r,n,predictions[cursor:cursor+n],now,stats)
                cursor+=n
            sent+=len(r.outputs)-before
            if len(r.outputs)==r.limit:
                free.append(r.slot)
            else:
                continuing.append(r)
        assert cursor==len(predictions)
        log.append([round(now,4),len(live),len(binding),n_prompt,n_decode,
                    len(pre),len(head),stalled,sent])
        live=continuing
    sync()
    total=1000*(clock()-start)
    essential=sum(len(r.prompt)+r.limit-1 for r in queue)
    assert engine.counts["core"]==2*(4*essential+stats["waste"])
    assert engine.counts["pre"]==essential+stats["rejected"]-stats["unstarted"]
    assert stats["accepted"]+stats["rejected"]==stats["proposed"]
    return dict(policy=policy,ms=round(total,4),stats=dict(stats),ticks=log,
                calls=dict(engine.calls),rows=dict(engine.counts),slots=slots,
                admitted=[round(r.admit,4) for r in queue],used=[r.slot for r in queue],
                tokens=[r.outputs for r in queue],
                times=[[round(v,4) for v in r.sent] for r in queue])
