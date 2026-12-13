"""Optimistic first-deadline bounds with a frozen schedule, never simulated gains."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import json
import sys


def matching(options):
    # Left nodes are new requests. Right nodes are observed first-touch
    # opportunities. Only the number of selected edges is optimized.
    assigned={}
    def add(j,seen):
        for u in options[j]:
            if u in seen:
                continue
            seen.add(u)
            if u not in assigned or add(assigned[u],seen):
                assigned[u]=j
                return True
        return False
    for j in options:
        add(j,set())
    assert len(set(assigned.values()))==len(assigned)
    assert all(u in options[j] for u,j in assigned.items())
    return assigned


def record(d,r):
    a=d["arrivals"]
    js=range(8,len(a))
    touch={}
    ticks=[]
    for now,ops,_,_,_,rows,end in r["events"]:
        for i,j,action in ops:
            if action in ("enter","select"):
                assert j not in touch and a[j]<=now
                touch[j]=(now,len(ticks),action)
            else:
                assert j in touch and action in ("promote","reload","resume")
        if rows:
            ticks.append(end)
    assert sorted(touch)==list(js)
    def enough(j,slot,prefix=1):
        # Even perfect proposals need one further step per output.
        # A saved chain may lack a node, or its depth may force a larger gap.
        p=d["initial"][j]
        now,t,_=touch[slot]
        if now<a[j]:
            return False
        for k in range(prefix):
            # New position k beyond the saved path can start only after
            # one previous graph created it. Ignore that constraint here.
            steps=max(k+4-p[0],4-(p[k] if k<len(p) else 0))
            if t+steps>len(ticks) or ticks[t+steps-1]>a[j]+500+100*k:
                return False
        return True
    labels={}
    counts=Counter()
    for j in js:
        now,t,kind=touch[j]
        first=r["times"][j][0]
        assert now<=first and first>=ticks[t+3-d["initial"][j][0]]
        all_ok=all(s<=a[j]+500+100*i for i,s in enumerate(r["times"][j]))
        if first<=a[j]+500:
            assert enough(j,j)
            group="pass" if all_ok else "late_followup"
        elif now>a[j]+500:
            group="expired_at_start"
        elif not enough(j,j):
            group="too_few_steps"
        else:
            group="late_after_start"
        if all_ok:
            assert enough(j,j,3)
        counts[group]+=1
        counts[group+"_R"+str(8*d["initial"][j][0])]+=1
        counts["starts_"+kind]+=1
        labels[j]=dict(group=group,kind=kind,delay=now-a[j],first=first-a[j],
                       within=r["times"][j][0]-now,depth=d["initial"][j][0])
    for k in (1,3):
        options={j:[u for u in js if enough(j,u,k)] for j in js}
        fixed=sum(j in options[j] for j in js)
        best=matching(options)
        counts["fixed"+str(k)]=fixed
        counts["free"+str(k)]=len(best)
        assert counts["pass"]<=fixed<=len(best)<=len(js)
    assert counts["fixed1"]==counts["pass"]+counts["late_followup"]+counts["late_after_start"]
    return dict(counts=counts,detail=labels)


def analyze(root,first,last):
    arms={}
    records=[]
    for n in range(first,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert d["status"]=="ok"
        for r in d["runs"]:
            x=record(d,r)
            k=r["arm"]
            arms.setdefault(k,Counter()).update(x["counts"])
            records.append(dict(batch=n,rep=r["rep"],arm=k,**x))
    return dict(summary=arms,records=records)


def test():
    # Exhaust all edge sets on 3x3. Unmatched left nodes can be assigned
    # arbitrary unused right nodes without changing the optimum.
    for bits in range(512):
        edges={j:[i for i in range(3) if bits & (1<<(j*3+i))] for j in range(3)}
        best=max(sum(u in edges[j] for j,u in enumerate(p)) for p in permutations(range(3)))
        assert len(matching(edges))==best


if __name__=="__main__":
    test()
    root,last=Path(sys.argv[1]),int(sys.argv[2])
    out=dict(reused=analyze(root,71,min(72,last)))
    if last>=73:
        out["heldout"]=analyze(root,73,last)
    if "--table" in sys.argv:
        for key,v in out.items():
            print("## "+("复用的输入" if key=="reused" else "留出输入"))
            print()
            print("| 方法 | 全程准时 | 后续才超时 | 首次调度时已超时 | 已无足够步数 | 调度后首项超时 | 原分配首项上界 | 重排首项上界 | 原分配前三项上界 | 重排前三项上界 |")
            print("|---|"+"---:|"*9)
            for k,x in v["summary"].items():
                cols=("pass","late_followup","expired_at_start","too_few_steps","late_after_start",
                      "fixed1","free1","fixed3","free3")
                print("| "+k+" | "+" | ".join(str(x[z]) for z in cols)+" |")
            if key=="reused" and "heldout" in out:
                print()
    else:
        print(json.dumps(out,indent=2))
