"""Exhaustive single-stream control check for 4 bands, independent of GPU timing."""
from functools import lru_cache
from itertools import combinations
from collections import Counter
import json

from frontier import Node,Stream
from document_cadence import advance
from eot_policy import clip
from eot_inputs import STOP
from audit_eot import change_chain


def readings(m,k):
    # Clean prefix and all first disagreements. A stop at the last
    # evaluated position can be a brand-new stop or a reconfirmation.
    good=list(range(1,k+1))
    yield good
    for i in range(k):
        for y in [*STOP,*([-1] if i<m-1 else [])]:
            u=good[:]
            u[i]=y
            yield u


@lru_cache(None)
def branches(left,p,flag):
    out=[]
    tokens=list(range(len(p)))
    for k in range(1,len(p)+1):
        for ys in readings(len(p),k):
            q,t,mark,emitted,lost,bad=change_chain(tokens,list(p),flag,ys,0,left)
            r=Stream(0,left,[Node(i,2*b) for i,b in enumerate(p)])
            r.stop=flag
            stats=Counter()
            advance(r,ys,0.,2,"eight",stats)
            clip(r)
            assert r.depths()==q and [a.token for a in r.path]==t
            assert r.stop==mark and emitted==r.outputs
            assert 2*lost==stats["waste"] and bad==bool(stats["miss"]+stats["corrected"])
            if flag and mark:
                assert min(q)>=min(p) and len(q)<=len(p)
            if flag and q and not mark:
                assert q[-1]==0
            out.append((left-len(emitted),tuple(q),mark,k,tuple(ys)))
    return tuple(out)


def exhaustive():
    count=edges=0
    # Include unreachable states as a stronger check. A predicted stop
    # always sits after a position already advanced at least one band.
    for left in range(1,33):
        for m in range(1,min(4,left)+1):
            for sub in combinations(range(4),m):
                p=sub[::-1]
                for f in (False,True):
                    if f and (m==left or p[-1]==0):
                        continue
                    count+=1
                    edges+=len(branches(left,p,f))
    return count,edges


def ceiling(cap,policy):
    # A relaxation with unbounded simultaneous loans. Unneeded bands
    # may all be lent even if no recipient is currently waiting.
    @lru_cache(None)
    def visit(left,p,mark,spent,owed):
        if not p:
            return 0,[]
        # Distinguish an outstanding hard loan from an open stop interval.
        # State 0 is unused, 1 active, 2 permanently closed.
        if spent==1 and not mark:
            spent=2
        hard=len(p)==left
        keepout=(1<<min(p))-1 if mark or hard else 0
        due=owed&~keepout
        # Reload every no-longer-exempt band immediately, even if it
        # is never used. This can only overcount actual re-uploads.
        owed&=keepout
        options=[(spent,owed)]
        if hard:
            options=[(spent,keepout)]
        elif mark and keepout and spent!=2:
            if policy=="seal" or (policy=="last" and len(p)==1):
                options.append((1,keepout))
        best=-1
        for used,mask in options:
            for n,q,f,k,ys in branches(left,p,mark):
                value,trail=visit(n,q,f,used,mask)
                if value>best:
                    best=value
                    path=[dict(left=left,depths=p,marker=mark,owed=mask,reload=due,
                               width=k,readouts=ys)]+trail
        return best+due.bit_count(),path
    count,witness=visit(cap,(0,),False,0,0)
    assert count==sum(x["reload"].bit_count() for x in witness)
    return dict(maximum=count,states=visit.cache_info().currsize,witness=witness)


if __name__=="__main__":
    states,edges=exhaustive()
    result={k:ceiling(32,k) for k in ("suppress","last","seal")}
    assert all(r["maximum"]<=3+(0 if k=="suppress" else 3) for k,r in result.items())
    print(json.dumps(dict(states=states,transitions=edges,policies=result),indent=2))
