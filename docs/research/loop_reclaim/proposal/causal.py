"""Current-information decisions on archived singleton intervals only.
No knowledge of the next admission time or next-round outcomes in decide().
Admission events, group membership and original greedy trajectories remain frozen.
"""
from budget import R,T,births,slab,SLABS,ROOT,save
import statistics as stats
import random

def decide(obs,hist,policy,budget,rng):
    # obs has no y, future boundary, or future budget information.
    def key(e):
        i,remaining,m=e
        if remaining<=8:return (-1,0,rng.random())
        if policy=='prev4':
            score=stats.mean(hist[i][-4:]) if hist.get(i) else 10
        elif policy=='last':
            score=hist[i][-1] if hist.get(i) else 10
        elif policy in ('shallow','gate'):
            score=m
        elif policy in ('random','tail'):score=0
        else:raise ValueError(policy)
        return (0,score,rng.random())
    elig=[e for e in obs if e[1]<=8 or (policy!='tail' and (policy!='gate' or e[2]<=3))]
    return {i for i,_,_ in sorted(elig,key=key)[:budget]}

def run(policy,seed,max_tiles=1):
    rng=random.Random(seed)
    # At a refill, the next head becomes eligible; evaluate only intervals
    # with known individual head length. Multi-request intervals are excluded.
    starts={T[j-1]:j for j in range(2,len(births))}
    assert len(starts)==len(births)-2
    outcomes={}; current=None; hist={}
    for t,g in enumerate(R):
        if t in starts:
            j=starts[t]; n,p,*_=births[j]; current=None
            if n==1:
                s=slab(1,p); k=SLABS.index(s)
                need=(p+6-SLABS[k-1]+7)//8 if k else 0
                if 0<need<=min(256,p)//8:
                    outcomes[j]=dict(remaining=need,events=[])
                    current=outcomes[j]
        obs=[(i,r,m) for i,r,m,y in g]
        chosen=set()
        if current and current['remaining']:
            chosen=decide(obs,hist,policy,min(max_tiles,current['remaining']),rng)
            current['remaining']-=len(chosen)
            cost=sum(max(0,y-8) for i,r,m,y in g if i in chosen)
            if chosen:current['events'].append((t,len(chosen),cost))
        for i,r,m,y in g:
            hist.setdefault(i,[]).append(min(8,y) if i in chosen else y)
    # Assess overlap with original admission AFTER all decisions. Count the
    # last round's liability even when no credit is given for its prefix work.
    slots=debit=cross=early=early_cross=edits=0
    for j,out in outcomes.items():
        full=out['remaining']==0
        cross+=int(full)
        last=0
        for t,tiles,loss in out['events']:
            slots+=tiles*8;debit+=loss;edits+=1
            if t<T[j]-1:early+=tiles*8
            else:last+=tiles
        early_cross+=int(full and last==0)
    return [len(outcomes),edits,slots,debit,cross,early,early_cross]
if __name__=='__main__':
    result=[]
    for rate in [1,2,4]:
        for policy in ('random','last','prev4','shallow','gate','tail'):
            cols=list(zip(*(run(policy,k,rate) for k in range(32))))
            fields=['eligible_heads','rounds','positions','debit','possible_cross','earlier_positions','earlier_cross']
            row=dict(max_tiles=rate,policy=policy,**dict(zip(fields,map(stats.mean,cols))))
            row.update(min_debit=min(cols[3]),max_debit=max(cols[3]))
            result.append(row)
            print(rate,policy,*[row[c] for c in fields])
        assert len({(x['positions'],x['earlier_cross']) for x in result[-6:-2]})==1
    save('causal.csv',result)
