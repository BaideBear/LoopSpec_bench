"""Fixed-trace reach of borrowing from live, unfinished verification chains.

One graph advances any position by at most one band, and a new position
enters at zero after that graph. No speedup or rescheduled queue is assumed.
"""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

from audit_chain_runtime import update


def gap(p,b):
    return min([b-u for u in p if u<=b]+[b+1])


def check_rule():
    # Relax the actual transition to every retained subset and an optional
    # zero-depth successor. Stalled positions may remain at the same depth.
    traces=0
    for size in range(1,5):
        for p in combinations(range(4),size):
            for b in range(4):
                attainable=set(p)
                h=gap(p,b)
                for step in range(h):
                    assert b not in attainable
                    attainable|={v+1 for v in attainable if v<3}|{0}
                assert b in attainable
                traces+=1
    assert traces==60
    return traces


def scan(d,r):
    assert r["arm"]=="slots" and r["match"] and r["checked"]
    at,work=d["arrivals"],d["work"]
    p=[s[:] for s in d["initial"]]
    toks=[s[:] for s in d["candidates"]]
    done=[0]*48
    at_slot=list(range(8))
    entered={j:0. for j in range(8)}
    origin=["saved" if s[0] else "cold" for s in p]
    windows=[]
    steps=[]
    for t,ops,_,_,masks,rows,end in r["events"]:
        for i,j,kind in ops:
            assert kind=="enter" and j not in entered and at[j]<=t
            assert done[at_slot[i]]==work[at_slot[i]]
            at_slot[i]=j
            entered[j]=t
        if not rows:
            continue
        busy=len(rows)==8 and not ops and masks==[15]*8
        queue=[j for j,a in enumerate(at) if a<=t and j not in entered]
        idx=len(steps)
        ids,ys=r["observations"][idx]
        assert ids==[]
        active=sum(k for _,_,k in rows)
        steps.append((t,end,active,at_slot[:],{i:q[:k] for i,q,k in rows}))
        offset=0
        for i,path,k in rows:
            a=at_slot[i]
            assert p[a]==path and len(toks[a])==len(path) and path
            left=work[a]-done[a]
            # An active chain still needs to draft at least one more input.
            if busy and left>len(path):
                assert k==len(path)
                h,b=max((gap(path,band),band) for band in range(4))
                if h>=2:
                    windows.append(dict(step=idx,t=t,slot=i,owner=a,depth=path,band=b,gap=h,
                                        source=origin[a],left=left,waiting=queue))
            if k:
                path2,t2,out,_,rejected=update(toks[a],p[a],list(range(k)),ys[offset:offset+k],
                                                done[a],work[a])
                if rejected:
                    origin[a]="rejection"
                elif path2 and len(path)==4:
                    origin[a]="pipeline"
                p[a],toks[a]=path2,t2
                before=done[a]
                done[a]+=len(out)
                assert r["times"][a][before:done[a]]==[end]*len(out)
                offset+=k
        assert offset==len(ys) and 1<=active<=32
    assert done==work and len(steps)==len(r["observations"]) and len(entered)==48
    # Reachability with a single R24 root confirmed before ordinary admission.
    # We credit zero cost to all remaining work at admission. Windows for
    # different requests may conflict. This is an intentionally loose ceiling.
    jobs=[]
    for j in range(8,48):
        fail=any(t>at[j]+500+100*i for i,t in enumerate(r["times"][j]))
        wait=entered[j]-at[j]
        jobs.append(dict(id=j,failed=fail,wait=wait,r24=d["initial"][j][0]==3,
                         demand=sum(entered[j]>at[j]+500+100*i for i in range(work[j]))))
        assert fail or wait<=500
    for x in windows:
        u=x["step"]
        h=x["gap"]
        i=x["slot"]
        for _,_,_,owners,paths in steps[u:u+h]:
            if owners[i]==x["owner"]:
                assert x["band"] not in paths.get(i,[])
        assert u+1<len(steps)
        t,end,used,owners,_=steps[u+1]
        assert owners[i]==x["owner"]
        x["finish"]=end
        x["spare"]=32-used
        x["reachable"]=[j for j in x["waiting"] if d["initial"][j][0]==3
                        and used<32 and end<=at[j]+500 and end<=entered[j]]
    for z in jobs:
        j=z["id"]
        k=z["demand"]
        if not z["failed"]:
            assert not k
            continue
        z["arrival"]=at[j]
        z["work"]=[4*m-sum(d["initial"][j][:m]) for m in range(1,k+1)]
        # A position needs 4 bands minus its saved ones. Each band occupies
        # one graph row even when multiple positions share a memory read.
        # Grant all positions in advance and all remaining steps at entry.
        # For a donor we stage in graph u, compute in u+1, and allow immediate
        # reuse of the memory. Pretend even overlapping loans are independent.
        z["supply"]={}
        for h in (3,2,0):
            available=Counter()
            if h:
                for x in windows:
                    if x["gap"]>=h and j in x["waiting"]:
                        available[x["step"]+1]+=1
            else:
                for u,(t,end,used,*_) in enumerate(steps):
                    if t>=at[j]:
                        available[u]=32-used
            supply=[]
            for m in range(1,k+1):
                due=at[j]+500+100*(m-1)
                assert due<entered[j]
                s=sum(min(m,32-steps[u][2],v) for u,v in available.items() if steps[u][1]<=due)
                supply.append(s)
            z["supply"][h]=supply
        assert all(u<=v<=w for u,v,w in zip(*z["supply"].values(),strict=True))
    return dict(jobs=jobs,windows=windows)


def summarize(cases,h):
    counts=Counter()
    for c in cases:
        windows=[x for x in c["windows"] if x["gap"]>=h]
        queued=[x for x in windows if x["waiting"]]
        counts.update(dict(total=len(c["jobs"]),windows=len(windows),queued=len(queued),
                           rejected=sum(x["source"]=="rejection" for x in queued),
                           cold=sum(x["source"]=="cold" for x in queued),
                           steps=len(set(x["step"] for x in queued))))
        reached={j for x in queued for j in x["reachable"]}
        rejected={j for x in queued if x["source"]=="rejection" for j in x["reachable"]}
        for z in c["jobs"]:
            if not z["failed"]:
                continue
            counts["failed"]+=1
            counts["failed24"]+=z["r24"]
            counts["potential"]+=z["r24"] and z["demand"]<=1
            counts["first"]+=z["id"] in reached
            counts["full"]+=z["id"] in reached and z["demand"]<=1
            counts["repair"]+=z["id"] in rejected and z["demand"]<=1
            counts["need_"+str(min(4,z["demand"]))]+=1
            if z["demand"]>0:
                counts["total_rows"]+=z["work"][-1]
                counts["needs_8"]+=z["demand"]>=8
                counts["fits"]+=all(u<=v for u,v in zip(z["work"],z["supply"][h],strict=True))
                counts["fits_free"]+=all(u<=v for u,v in zip(z["work"],z["supply"][0],strict=True))
    return dict(counts)


def collect(root):
    out=dict(rule_checks=check_rule(),cases=[])
    for n in (82,83,84):
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert d["status"]=="ok" and d["cfg"]["cap"]==8
        for r in d["runs"]:
            if r["arm"]=="slots":
                out["cases"].append(dict(batch=n,rep=r["rep"],**scan(d,r)))
    assert len(out["cases"])==6
    out["counts"]={key:{h:summarize(items,h) for h in (3,2)} for key,items in
                   (("82",out["cases"][:2]),("83-84",out["cases"][2:]))}
    return out


if __name__=="__main__":
    d=collect(Path(sys.argv[1]))
    if "--table" in sys.argv:
        print("| 批次 | 可连续借出步数下限 | 有排队的窗口 / 图步 | 其中纠错后窗口 | 未达标 / 新到 | 根为 R24 | 只提前一项仍有机会 | 可赶上首项 | 同时可赶第二项 | 其中可能借自纠错链 |")
        print("|---|"+"---:|"*9)
        for tag,rows in d["counts"].items():
            for h,x in rows.items():
                print(f'| {tag} | {h} | {x["queued"]} / {x["steps"]} | {x["rejected"]} | '
                      f'{x["failed"]} / {x["total"]} | {x["failed24"]} | {x["potential"]} | '
                      f'{x["first"]} | {x["full"]} | {x["repair"]} |')
        print()
        print("| 批次 | 最少空闲步 | 完整入场已晚 | 至少需提前 4 / 8 项 | 所需图行步合计下限 | 借用每窗口 1 行尚可能 | 放开至所有空行尚可能 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for tag,rows in d["counts"].items():
            for h,x in rows.items():
                print(f'| {tag} | {h} | {x["failed"]-x.get("need_0",0)} | '
                      f'{x["need_4"]} / {x["needs_8"]} | {x["total_rows"]} | {x["fits"]} | {x["fits_free"]} |')
    else:
        print(json.dumps(d,indent=2))
