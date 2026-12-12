"""Spend remaining rows on guesses only. Never read discarded KV or states."""
from dataclasses import dataclass

from document_stream import Node


MODES=("copy","recycle","fallback")
POLICIES=tuple(base+"_"+mode for base in ("four","eight") for mode in MODES)
POLICIES+=("eight_priority","eight_tail","switch_copy","switch_fallback",
           "switch_priority","switch_tail","four_priority")


@dataclass
class Guess(Node):
    origin: str = ""


def copied(ctx,n):
    # Contiguous, local and strictly left of the next output. Prefer a
    # longer suffix, break ties by recency. No target tokens or other requests.
    end=len(ctx)
    for size in range(min(8,end-1),0,-1):
        key=ctx[-size:]
        for stop in range(end-1,size-1,-1):
            if ctx[stop-size:stop]==key:
                return ctx[stop:stop+n]
    return []


def offer(r, docs, n, mode):
    if mode in ("copy","fallback"):
        ctx=docs[r.idx]+r.prompt+r.outputs[:-1]+[x.token for x in r.path]
        suffix=copied(ctx,n)
        if suffix:
            return "copy",suffix
    if mode in ("recycle","fallback"):
        return "recycle",getattr(r,"discarded",[])[:n]
    return "",[]


def fill(live, docs, counts, cap, policy, stats):
    available=cap-sum(counts.values())
    if not available:
        return
    mode=policy.split("_",1)[1]
    priority=mode in ("priority","tail")
    if mode=="tail" and 8*len(live)>cap:
        mode="copy"
    elif priority:
        mode="fallback"
    offers=[]
    for r in live:
        if r.pending or counts[r.idx]!=len(r.path) or r.path[-1].depth:
            continue
        n=min(4,16-len(r.path),r.limit-len(r.outputs)-len(r.path))
        if n<=0:
            continue
        src,ids=offer(r,docs,n,mode)
        # Source-first across requests. Never put the kth token before
        # its own predecessors, even for a lower-priority source.
        rank=int(priority and src=="recycle")
        offers.extend((rank,i,r.sent[-1],r.idx,r,src,tok) for i,tok in enumerate(ids))
    for _,_,_,idx,r,src,tok in sorted(offers)[:available]:
        counts[idx]+=1
        r.path.append(Guess(tok,origin=src))
        stats["proposed"]+=1
        stats[src+"_tries"]+=1


def charge(nodes,success,stats):
    for c in nodes:
        if isinstance(c,Guess):
            stats[c.origin+("_kept" if success else "_lost")]+=1
            stats[c.origin+"_spent"]+=c.depth
