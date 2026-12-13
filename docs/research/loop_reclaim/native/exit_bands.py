"""A frozen-trace diagnostic for releasing shallow bands before the last output.

No simulation of faster service. One possible donor per step. Only the observed
prefix, arrivals and GPU-ready masks decide offers. Future rows diagnose reuse.
"""
from collections import Counter
from pathlib import Path
import json
import sys


def opportunities(d,r,threshold):
    assert r["arm"] in ("slots","fifo_full") and not r["bands"] and not r["prefetch"]
    owners=list(range(8))
    admitted=set(owners)
    w=d["work"]
    a=d["arrivals"]
    result=[]
    active={}
    seen=set()
    done=[0]*len(w)
    for now,ops,_,_,masks,rows,end in r["events"]:
        for i,j,op in ops:
            assert i<8 and op=="enter" and j not in admitted
            prev=owners[i]
            assert done[prev]==w[prev]
            if prev in active:
                x=active.pop(prev)
                x.update(successor=j,admitted=now,already_arrived=a[j]<=x["at"],
                         same=j==x["front"],prefetched_depth=d["initial"][j][0])
            owners[i]=j
            admitted.add(j)
        q=[j for j,b in enumerate(a) if j not in admitted and b<=now]
        # Probe one outgoing slot on an otherwise idle link. We do not
        # reserve a particular successor in the measured runtime.
        choices=[]
        for i,p,k in rows:
            j=owners[i]
            if j in active and p[-1]<active[j]["depth"]:
                active[j].setdefault("rollback",now)
            left=w[j]-done[j]
            if (q and masks==[15]*8 and 1<=left<=threshold and left==len(p)
                and p[-1] and j not in seen):
                assert k==len(p) and not ops and p==sorted(set(p),reverse=True)
                choices.append((4-p[-1],j,i,p))
        if choices:
            lead,j,i,p=min(choices)
            seen.add(j)
            row=dict(donor=j,slot=i,at=now,left=w[j]-done[j],depth=p[-1],
                     front=min(q,key=lambda x:(a[x],x)),predicted_steps=lead,steps=0)
            result.append(row)
            active[j]=row
        for i,p,k in rows:
            j=owners[i]
            if j in active:
                active[j]["steps"]+=1
            while done[j]<w[j] and r["times"][j][done[j]]==end:
                done[j]+=1
            if j in active and done[j]==w[j]:
                active[j]["finish"]=end
    assert done==w and len(result)==len(seen)
    assert all("finish" in x and x["finish"]>x["at"] for x in result)
    if threshold==1:
        assert all("rollback" not in x for x in result)
    return result


def analyze(root,last):
    assert 78<=last<=80
    runs=[]
    for n in range(75,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        arm="fifo_full" if n<78 else "slots"
        group=[r for r in d["runs"] if r["arm"]==arm]
        assert len(group)==2
        for r in group:
            for h in (1,2,3):
                samples=opportunities(d,r,h)
                counts=Counter()
                for x in samples:
                    counts["probes"]+=1
                    counts["rollback"]+="rollback" in x
                    counts["reuse"]+="successor" in x
                    if not x.get("already_arrived",False) or "rollback" in x:
                        continue
                    counts["visible"]+=1
                    counts["fifo"]+=int(x["same"])
                    counts["root24"]+=int(x["prefetched_depth"]==3)
                    counts["steps_2"]+=int(x["steps"]>=2)
                    counts["steps_3"]+=int(x["steps"]>=3)
                    counts["ms"]+=x["finish"]-x["at"]
                    counts["bands"]+=x["depth"]
                runs.append(dict(batch=n,arm=arm,rep=r["rep"],h=h,counts=counts,events=samples))
    return runs


def show(runs):
    print("| 参考队列 | 剩余上限 | 实际交接 | 探测 | 回用旧段 | 探测后换人 | 后继已到且未回用 | 其中队首 | 其中根 R24 | 窗口至少 2 / 3 步 | 平均窗口 ms |")
    print("|---|"+"---:|"*10)
    for first,last in ((75,77),(78,78),(79,80)):
        for h in (1,2,3):
            items=[r for r in runs if first<=r["batch"]<=last and r["h"]==h]
            if not items:
                continue
            q=sum((r["counts"] for r in items),Counter())
            label=str(first) if first==last else f'{first}–{items[-1]["batch"]}'
            ms=q["ms"]/q["visible"] if q["visible"] else 0.
            print(f'| {label} {items[0]["arm"]} | {h} | {40*len(items)} | '
                  f'{q["probes"]} | {q["rollback"]} | {q["reuse"]} | {q["visible"]} | '
                  f'{q["fifo"]} | {q["root24"]} | {q["steps_2"]} / {q["steps_3"]} | {ms:.1f} |')


if __name__=="__main__":
    runs=analyze(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(runs)
    else:
        print(json.dumps(runs,indent=2))
