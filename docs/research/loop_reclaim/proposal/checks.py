"""Sensitivity to tie-breaking and to the frozen prefill groups. Run from LoopSpec_bench."""
from budget import replay_budget, ROOT, save, R, T, births, slab, statistics
from collections import Counter
from infer import json

def make_output():
    options=[('base',{}),('cap64',{'cap':64}),('cap128',{'cap':128}),
             ('singleton',{'singleton':True}),('after_first',{'start':35}),
             ('one_bucket',{'goal':True})]
    results=[]
    for name,opts in options:
        for tag in ('match','last','history4','random','oracle','tail'):
            n=1 if tag in ('oracle','tail') else 32
            rs=[replay_budget(**opts,tag=tag,seed=k)[0] for k in range(n)]
            loss=[e['round_local_foregone'] for e in rs]
            s=rs[0]
            assert len({e['positions_to_R24'] for e in rs})==1
            results.append(dict(scenario=name,selector=tag,seeds=n,positions=s['positions_to_R24'],
                n_rounds=s['steps_used'],n_groups=s['groups_used'],n_crossed=s['groups_crossing_slab'],
                slab_diff=s['slab_delta'],pct_pending_core=s['pct_pending_core'],
                mean_loss=statistics.mean(loss),min_loss=min(loss),max_loss=max(loss)))
    save('controls.csv',results)
    save('rounds.csv',[dict(round_index=t,live=len(g),commit=sum(v for _,_,_,v in g),
                         match_le3=sum(m<=3 for _,_,m,v in g),
                         ending=sum(v==rem for _,rem,m,v in g),
                         first_appearance=sum(v[0] for s,v in zip(T,births) if t==s)) for t,g in enumerate(R)])
    d=dict(rounds=len(R),lane_rounds=sum(map(len,R)),commit=sum(v for g in R for _,_,_,v in g),
        active_histogram=dict(sorted(Counter(map(len,R)).items())),max_live=max(map(len,R)),
        pending_at_second_prefill=births[1][4],post_initial_groups=len(births)-2,
        hypothetical_all_fused_extra_slots=sum((32-e[2])*16 for e in births[2:]),
        nominal_live_decode_positions=sum(map(len,R))*16,arrival_prompt_tokens=sum(e[1] for e in births),
        note="Counts and shape proxies on a frozen trajectory, no counterfactual timings or measured speedups.")
    (ROOT/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)
if __name__=='__main__':
    make_output()
