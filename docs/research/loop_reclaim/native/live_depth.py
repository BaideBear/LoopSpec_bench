"""Depth at real loan boundaries and potential victim choices on no-loan runs."""
from collections import Counter
from pathlib import Path
import json
import sys
from audit_band import audit
from audit_traffic import paths_by_session
from relay import BASE


def examine(d,r):
    cfg=d["cfg"]
    dt=cfg["tick_ms"]
    copy=cfg["copy_ms"]
    due=4*dt+2*copy
    owners=list(range(8))
    entry=[0]*8
    done=[0]*len(d["work"])
    paths=paths_by_session(8,8,r["events"])
    stats=Counter()
    guests=[]
    victims=[]
    distinct=set()
    for idx,(now,ops,pending,_,masks,rows,end) in enumerate(r["events"]):
        assert not pending
        if r["arm"]==BASE[0] and not ops and masks==[15]*8:
            queued=[j for j,a in enumerate(d["arrivals"]) if a<=now and paths[j] and j not in owners]
            if queued and all(now-d["arrivals"][j]<1250 for j in queued) and all(paths[j] for j in owners):
                candidates=[]
                for i,j in enumerate(owners):
                    left=d["work"][j]-done[j]
                    if j>=2 and done[j]-entry[i]>=3 and left>2 and now+due<=r["times"][j][done[j]-1]+750:
                        candidates.append((left,r["times"][j][done[j]-1],-i,j))
                if candidates:
                    selected=max(candidates)[-1]
                    eligible=[k for *_,k in candidates if paths[k][0][0]==3]
                    if eligible:
                        choice=max(x for x in candidates if x[-1] in eligible)[-1]
                        stats["any_deep"]+=1
                        stats["sacrifice"]+=d["work"][selected]-done[selected]-d["work"][choice]+done[choice]
                    stats.update(opportunities=1,candidates=len(candidates),deep_candidates=len(eligible),
                                 current_deep=int(paths[selected][0][0]==3))
                    distinct.update(k for *_,k in candidates)
        for i,b,*kind in ops:
            j=owners[i]
            if kind==["visit"]:
                assert 3<=done[j]-entry[i] and d["work"][j]-done[j]>2
                assert now+due<=r["times"][j][done[j]-1]+750
                assert paths[b][0][0]==3 and not done[b]
                victims.append(dict(step=idx,id=j,guest=b,depth=8*paths[j][0][0],
                                    delivered=done[j],last_gap=now-r["times"][j][done[j]-1]))
            if kind==["return"]:
                assert done[j]==1 and paths[j]
                guests.append(dict(step=idx,id=j,depth=8*paths[j][0][0]))
            owners[i]=b
            entry[i]=done[b]
        for i,p,k in rows:
            j=owners[i]
            assert p==paths[j].popleft()
            if 3 in p[:k]:
                assert r["times"][j][done[j]]==end
                done[j]+=1
    assert done==d["work"] and not any(paths.values())
    stats.update(unique_candidates=len(distinct))
    assert [v["guest"] for v in victims]==[g["id"] for g in guests]
    return dict(arm=r["arm"],rep=r["rep"],stats=stats,actual=victims,after_visit=guests)


def report(root):
    result={}
    for name,indices in (("known",range(57,61)),("new",range(61,63))):
        stats=Counter()
        start=Counter()
        victims=Counter()
        guests=Counter()
        seen=set()
        deep=set()
        cases={}
        for n in indices:
            path=root/f"traffic{n}.json"
            d=json.loads(path.read_bytes())
            assert audit(path)==json.loads((root/f"traffic{n}_audit.json").read_text())
            start.update(8*p[0] for p in d["initial"][8:])
            cases[n]=[examine(d,r) for r in d["runs"] if r["arm"] in BASE]
            for case in cases[n]:
                stats.update(case["stats"])
                victims.update(v["depth"] for v in case["actual"])
                guests.update(v["depth"] for v in case["after_visit"])
                for v in case["actual"]:
                    key=(n,v["id"],v["delivered"])
                    seen.add(key)
                    if v["depth"]==24:
                        deep.add(key)
        result[name]=dict(initial=start,all_candidates=stats,actual_victims=victims,
                          after_visit=guests,distinct_checkpoints=len(seen),
                          distinct_deep=len(deep),cases=cases)
    return result


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1])),indent=2))
