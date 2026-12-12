"""Static trace accounting. No requests, weights, timers, GPU or generated claims."""
import csv,random,statistics,math
from infer import replay,births, A,Path
R,T=replay()
ROOT=Path(__file__).resolve().parent
def save(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

# Prefix worker advances queued prompt tokens from loops 1..24 while the retained
# decode positions are at loops 9..32. The first 8 and last 8 are not interchangeable.
SLABS=(128,192,256,320,384,448,512,640,768,896,1024,1280,1536,2048)
def slab(n,q):
    return next(x for x in SLABS if x>=q+(6-n)+1)
def replay_budget(gate=3, cap=256, unit=8, max_tiles=4, tag='match', seed=42, singleton=False, start=0, goal=False):
    # This counterfactual freezes arrivals, original cohort boundaries, and all
    # acceptance outcomes. Forecasts of actual speed require running new paths.
    rng=random.Random(seed)
    detail=[]; slots=loss=nsteps=0
    history={}; total_good=0; crossed=0; reduced=0; used=0
    for j in range(2,len(births)):
        num,prompt,_,_,_=births[j]
        # Conservative within the archived group: even if all constituent
        # prompts need a partial tile, the usable length is at least this much.
        available=max(0,(prompt-num*(unit-1)+unit-1)//unit)*unit
        limit=min(cap,available) if (not singleton or num==1) else 0
        before=slab(num,prompt)
        if goal:
            idx=SLABS.index(before)
            cost=prompt+7-num-SLABS[idx-1] if idx else cap+1
            minimum=unit*math.ceil(cost/unit)
            limit=minimum if minimum<=limit else 0
        # Do not use the decode round immediately preceding the group's first
        # appearance, which can already be fused with its own admission.
        count=cut=spent=used_steps=0
        for t in range(T[j-1],T[j]):
            group=R[t]
            if t<T[j]-1 and t>=start:
                available_n=min(max_tiles,(limit-count)//unit)
                if tag=='tail': elig=[r for r in group if r[1]<=16-unit]
                else: elig=[r for r in group if r[1]<=16-unit or r[2]<=gate]
                k=min(len(elig),available_n)
                # Comparators receive the SAME k, including its dependence on the
                # shallow gate. They test only which request to shorten, not how many.
                certain=[r for r in group if r[1]<=16-unit]
                uncertain=[r for r in group if r[1]>16-unit]
                idx={r[0]:rng.random() for r in group}
                def key(r):
                    h=history.get(r[0],[])
                    score={'match':r[2], 'tail':0, 'last':h[-1] if h else 10,
                           'history4':statistics.mean(h[-4:]) if h else 10,
                           'random':0,'oracle':max(0,r[3]-16+unit)}[tag]
                    return score,idx[r[0]]
                chosen=(certain+sorted(uncertain,key=key))[:k]
                cut+=sum(max(0,y-(16-unit)) for _,_,_,y in chosen)
                count+=k*unit
                spent+=sum(1 for r in chosen if r[1]>16-unit)
                used_steps+=int(k>0)
            for rid,rem,m,y in group:
                history.setdefault(rid,[]).append(y)
        smaller=slab(num,prompt-count)
        detail.append(dict(group=j,first_round=T[j],requests=num,prompt_tokens=prompt,
                      earlier_rounds=max(0,T[j]-1-max(start,T[j-1])),donor_rounds=used_steps,
                      prompt_positions_r24=count,round_local_tokens_foregone=cut,
                      original_slab=before,hypothetical_partial_slab=smaller))
        crossed+=int(before>smaller)
        reduced+=before-smaller
        used+=int(count>0)
        slots+=count;loss+=cut;nsteps+=used_steps;total_good+=spent
    return dict(policy=tag,gate=gate,prefix_cap=cap,unit=unit,max_tiles=max_tiles,
            singleton_only=singleton,skip_first=start,stop_at_first_bucket=goal,
            groups_used=used,steps_used=nsteps,positions_to_R24=slots,
            pct_pending_core=round(100*slots*24/(14720*32),3),
            pct_all_prompt_core=round(100*slots*24/(20476*32),3),
            round_local_foregone=loss,pct_total_decode=round(100*loss/32704,3),
            groups_crossing_slab=crossed,slab_delta=reduced,at_risk_tiles=total_good),detail

if __name__=='__main__':
    full=[];res=[]
    for k in range(8):
        ids=[(m,y) for m,y in A if m<=k]
        lost=sum(max(0,y-8) for m,y in ids)
        full.append(dict(max_match=k,eligible=len(ids),positions=len(ids)*8,
                         lost=lost,lost_pct=round(lost/32704*100,3),
                         late_crossings=sum(y>8 for m,y in ids)))
        for cap in (64,128,256):
            for opts in ({},{'singleton':True},{'start':35},{'goal':True}):
                res.append(replay_budget(k,cap,**opts)[0])
    save("unconstrained.csv",full)
    save('sweep.csv',res)
    for tag in ('match','tail','last','history4','random','oracle'):
        row,detail=replay_budget(tag=tag)
        if tag=='match':save('admission.csv',detail)
        print(tag,row['positions_to_R24'],row['round_local_foregone'],row['pct_pending_core'],row['groups_crossing_slab'])
    for o in ({},{'cap':128},{'singleton':True},{'start':35},{'goal':True}):
        print(replay_budget(**o)[0])
