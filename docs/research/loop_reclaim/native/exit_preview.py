"""One offer per busy interval, evaluated against unchanged full admissions.

If the next admission is to a different slot, the pooled version would need
a cross-slot block map. Both count only the next admission, never future
matches down the queue. No predicted time saving is added to the results.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from booking import schedule


def probe(d,r,threshold,mode,guard=False):
    fifo=r["arm"]=="fifo_full"
    assert fifo or r["arm"]=="slots"
    assert not r["bands"] and not r["prefetch"] and mode in ("oldest","forecast")
    N=8
    owners=list(range(N))
    admitted=set(owners)
    w,a,c=d["work"],d["arrivals"],d["cfg"]
    done=[0]*len(w)
    proposals=[]
    active=None
    seen=set()
    for now,ops,_,_,masks,rows,end in r["events"]:
        assert all(i<N and act=="enter" for i,j,act in ops)
        p={i:path for i,path,k in rows}
        if active is not None:
            i=active["slot"]
            j=active["donor"]
            assert j==owners[i]
            if done[j]<w[j] and i in p and min(p[i])<active["depth"]:
                active["result"]="rollback"
                active=None
            elif ops:
                target=active["target"]
                slots={b:i0 for i0,b,_ in ops}
                active.update(result="match" if target in slots else "other",entry=now,
                              local=slots.get(target)==i,actual=list(slots))
                active=None
            elif rows and sum(count for _,_,count in rows)<32:
                # At least one *later* graph with a spare row before
                # full admission. No extra execution or timing is assumed.
                assert now>=active["at"]
                active["spare"]+=1
        for i,j,_ in ops:
            assert j not in admitted and done[owners[i]]==w[owners[i]]
            owners[i]=j
            admitted.add(j)
        q={j:(at,d["initial"][j],[]) for j,at in enumerate(a) if at<=now and j not in admitted}
        if active is None and q and not ops and masks==[15]*N:
            assert len(p)==N
            donors=[]
            resident=[]
            for i,j in enumerate(owners):
                left=w[j]-done[j]
                resident.append((left,p[i][0]))
                if j not in seen and left==len(p[i])<=threshold and p[i][-1]>0:
                    donors.append((4-p[i][-1],j,i))
            if guard:
                donors=[v for v in donors if p[v[2]]==[3,2] or len(p[v[2]])==1]
            if donors:
                _,j,i=min(donors)
                seen.add(j)
                target=min(q,key=lambda b:(a[b],b))
                if mode=="forecast" and not fifo:
                    order,_=schedule(now,resident,q,c,"slots",False)
                    target=order[0]
                active=dict(slot=i,donor=j,target=target,at=now,depth=min(p[i]),
                            left=w[j]-done[j],root=d["initial"][target][0],spare=0)
                proposals.append(active)
        for i,path,_ in rows:
            j=owners[i]
            while done[j]<w[j] and r["times"][j][done[j]]==end:
                done[j]+=1
    assert not active and done==w
    stats=Counter(offers=len(proposals))
    for x in proposals:
        result=x["result"]
        stats[result]+=1
        if result=="match":
            stats["same"]+=x["local"]
            stats["spare"]+=x["spare"]>0
            stats["ready24"]+=x["spare"]>0 and x["root"]==3
            stats["ms"]+=x["entry"]-x["at"]
    assert stats["offers"]==stats["match"]+stats["other"]+stats["rollback"]<=40+stats["rollback"]
    if threshold==1:
        assert not stats["rollback"]
    if fifo:
        assert not stats["other"]
    return dict(stats=stats,records=proposals)


def read(root,last):
    assert 78<=last<=80
    results=[]
    for n in range(75,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        arm="fifo_full" if n<78 else "slots"
        rows=[r for r in d["runs"] if r["arm"]==arm]
        assert len(rows)==2
        for r in rows:
            for mode in ("oldest","forecast"):
                for k in (1,2,3,"2G"):
                    out=probe(d,r,2 if k=="2G" else k,mode,k=="2G")
                    results.append(dict(batch=n,rep=r["rep"],mode=mode,h=k,arm=arm,**out))
    return results


def report(runs):
    print("| 批次 | 选人 | 余项上限 | 交接 | 探测 | 提前回用 | 下次入场命中 | 其中同槽 | 命中且有空行 | 再要求根 R24 | 命中等待 ms |")
    print("|---|---|"+"---:|"*9)
    for start,last in ((75,77),(78,78),(79,80)):
        for mode in ("oldest","forecast"):
            if start==75 and mode=="forecast":
                continue
            for k in (1,2,3,"2G"):
                rows=[r for r in runs if r["mode"]==mode and r["h"]==k and start<=r["batch"]<=last]
                if not rows:
                    continue
                label=f'{start}–{rows[-1]["batch"]}' if start!=last else str(start)
                q=sum((r["stats"] for r in rows),Counter())
                ms=q["ms"]/max(q["match"],1)
                print(f'| {label} | {mode} | {k} | {40*len(rows)} | {q["offers"]} | '
                      f'{q["rollback"]} | {q["match"]} | {q["same"]} | {q["spare"]} | '
                      f'{q["ready24"]} | {ms:.1f} |')


if __name__=="__main__":
    a=read(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        report(a)
    else:
        print(json.dumps(a,indent=2))
