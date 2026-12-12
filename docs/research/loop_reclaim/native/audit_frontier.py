"""Independent transfer, scheduling and token accounting on cluster CPU."""
from collections import Counter,defaultdict
from itertools import product
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys


def p95(a):
    return sorted(a)[ceil(.95*len(a))-1]


def check(d,row):
    n,m,k=d["n"],d["cold"],d["steps"]
    assert len(row["times"])==len(row["tokens"])==n
    assert row["match"] and (row["rep"]!=0 or row["history_verified"])
    by_time=defaultdict(list)
    for i,ts in enumerate(row["times"]):
        first=d["base"][i]
        assert first==d["reference"][i][:len(first)]
        assert row["tokens"][i]==d["reference"][i][:len(first)+k]
        assert len(ts)==k and ts==sorted(ts) and 0<ts[0]<=ts[-1]<=row["ms"]
        for t in ts:
            by_time[t].append(i)
    plan=row["order"]
    assert sorted(plan)==[[i,j] for i in range(m) for j in range(4)]
    markers=row["transfer"]
    assert len(markers)==4*m+1 and markers==sorted(markers)
    assert 0<=markers[0]<=markers[-1]<=row["ms"]+.2
    prev=0
    issued=0
    pre=calls=0
    tlast=0
    before_all=0
    before_own=0
    delivered=[0]*n
    for at,seen,depths,counts,after in row["trace"]:
        assert tlast<at and prev<=seen<=after<=4*m
        if not tlast:
            assert depths==d["paths"]
        assert len(depths)==len(counts)==n and sum(counts)>0
        assert sum(counts)<=4*n
        tlast=at
        prev=after
        issued+=sum(counts)
        a=0
        for i,(p,num) in enumerate(zip(depths,counts)):
            assert p==sorted(p,reverse=True) and set(p)<=set(range(4))
            assert 0<=num<=len(p)
            assert bool(p)==(delivered[i]<k)
            assert len(p)+delivered[i]<=k
            ready={j for u,j in plan[:seen] if u==i}
            if i>=m:
                assert num==len(p)
            else:
                assert all(h in ready for h in p[:num])
                enabled=(row["policy"]!="bulk" or seen==len(plan)) and (
                         row["policy"]!="page" or len(ready)==4)
                if not enabled:
                    assert not num
                elif num<len(p):
                    assert p[num] not in ready
            a+=p[:num].count(0)
            possible=p[:num].count(3)
            commits=by_time[at].count(i)
            assert int(bool(possible))<=commits<=possible
            delivered[i]+=commits
            if i<m:
                before_all+=commits*int(after<len(plan))
                before_own+=commits*int(sum(u==i for u,j in plan[:after])<4)
        pre+=a
        calls+=int(a>0)
    assert delivered==[k]*n
    assert row["rows"]==dict(pre=pre,core=2*issued,head=issued)
    assert row["calls"]==dict(pre=calls,core=2*len(row["trace"]),head=len(row["trace"]))
    stats=Counter(row["stats"])
    assert stats["waste"]+8*k*n==2*(issued+sum(sum(p) for p in d["paths"]))
    result=dict(drain=row["ms"],all_ms=markers[-1],common_ms=markers[0],early=before_all,
                partial=before_own,graphs=len(row["trace"]),waste=stats["waste"])
    for label,times in [("cold",row["times"][:m]),("hot",row["times"][m:])]:
        if not times:
            continue
        for j in sorted(set([1,2,4,8,k])):
            values=[x[j-1] for x in times]
            result[label+str(j)]=mean(values)
            result[label+str(j)+"_max"]=max(values)
        gaps=[v-u for ts in times for u,v in zip(ts,ts[1:])]
        result[label+"_gap95"]=p95(gaps)
        result[label+"_gapmax"]=max(gaps)
        result[label+"_mean"]=mean(t for ts in times for t in ts)
    return result


def audit(path):
    d=json.loads(path.read_text())
    assert d["status"]=="ok"
    m=d["cold"]
    unit=2*55*96*2
    variants=d.get("snapshots",{})
    size=d["private_width"]*m*133*unit
    if variants:
        assert set(variants)>={"restart","root","hint","chain"}
        for name,info in variants.items():
            p=info["paths"]
            assert p[m:]==d["paths"][m:]
            for i,z in enumerate(p[:m]):
                orig=d["paths"][i]
                expected={"restart":[0],"root":orig[:1],"hint":orig[:1]+[0]*(len(orig)>1),
                          "chain":orig,"ids":[0]*len(orig),
                          "root_ids":orig[:1]+[0]*len(orig[1:]),
                          "pair_ids":orig[:2]+[0]*len(orig[2:])}[name]
                assert z==expected
            cells=sum(132*len(d["base"][i])+sum(3+32*k for k in z if k)
                      for i,z in enumerate(p[:m]))
            assert info["private"]==unit*cells
        size=variants["chain"]["private"]
    assert d["bytes"]==dict(history=d["length"]*m*132*unit,private=size,band=d["length"]*32*unit)
    assert len(set(d["ids"]))==len(set(d["inputs"]))==d["n"]
    keys=set(product(range(d["repeats"]),d["policies"],variants or ["all"]))
    results=defaultdict(list)
    for row in d["runs"]:
        name=row.get("snapshot","all")
        keys.remove((row["rep"],row["policy"],name))
        label=name+"_"+row["policy"] if variants else row["policy"]
        data=dict(d,paths=variants[name]["paths"]) if variants else d
        results[label].append(check(data,row))
    assert not keys
    return dict(matches=d["n"]*d["steps"]*len(d["runs"]),paths=d["paths"][:m],bytes=d["bytes"],
                means={method:{k:round(mean(x[k] for x in runs),4) for k in runs[0]}
                       for method,runs in results.items()})


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
