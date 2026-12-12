"""Overlap the last eight prompt loops with the first eight speculative loops.

Only one speculative position is allowed across that boundary. A final
readout is always full history, even when the provisional one was shortened.
"""
POLICIES=("late","late_free","mode24")


def reserve(live,counts,cap,estimates,policy,stats):
    # Called after an ordinary allocation. An input can finish this epoch iff
    # all outstanding rows are selected and the last position has reached R24.
    free=cap-sum(counts.values())
    final={r.idx for r in live if r.pending and counts[r.idx]==r.pending and r.ages[-1]==3}
    lenders=[r for r in live if r.pending and r.idx not in final and counts[r.idx]]
    lenders.sort(key=lambda r:(-sum(4-x for x in r.ages),-r.idx))
    tails=[r for r in live if not r.pending and len(r.path)>=3 and r.path[-1].depth==0]
    tails.sort(key=lambda r:(-len(r.path),-r.sent[-1],r.idx))
    taken={}
    for r in live:
        if r.idx not in final:
            continue
        assert r.idx in estimates
        if free:
            free-=1
            stats["free_rows"]+=1
        elif policy=="late_free":
            continue
        elif lenders:
            donor=lenders[0].idx
            counts[donor]-=1
            if not counts[donor]:
                lenders.pop(0)
            stats["prompt_loans"]+=1
        elif tails:
            counts[tails.pop(0).idx]-=1
            stats["decode_loans"]+=1
        else:
            continue
        taken[r.idx]=estimates[r.idx]
    assert len(taken)+sum(counts.values())<=cap
    return taken
