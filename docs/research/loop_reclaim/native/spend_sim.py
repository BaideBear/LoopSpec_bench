"""n33, CPU only. Shift the recorded per-user clock after a new admission."""
import json
from pathlib import Path
from statistics import mean
import sys

from spend_admit import decide
from pool_policy import admissions

RULES=("original","arrival","short","plain","earliest","least","window")


def simulate(d,r,rule):
    at,w=d["arrivals"],d["work"]
    start={j:0 for j in range(8)}
    phases={j:[] for j in range(48)}
    for t,ent,done,moves,rows,end in r["events"]:
        for j in ent:
            start[j]=t
        for j,l,p,k in rows:
            phases[j].append((t-start[j],p))
    deliver=[[t-start[j] for t in seq] for j,seq in enumerate(r["times"])]
    active=list(range(8))
    pending=set(range(8,48))
    admitted={j:0 for j in active}
    now=0.
    while pending:
        active=[j for j in active if admitted[j]+deliver[j][-1]>now]
        q=sorted(j for j in pending if at[j]<=now)
        if len(active)<9 and q:
            paths={j:d["initial"][j] for j in q}
            left={j:w[j] for j in q}
            for j in active:
                age=now-admitted[j]
                paths[j]=next(p for t,p in reversed(phases[j]) if t<=age)
                left[j]=w[j]-sum(t<=age for t in deliver[j])
            who=admissions("rank9",now,active,paths,left,q,at,d["cfg"]) if rule=="original" else (
                decide(rule,9,now,active,paths,left,q,at,d["cfg"]))
            assert len(who)==min(9-len(active),len(q))
            for j in who:
                admitted[j]=now
                active.append(j)
                pending.remove(j)
        possible=[admitted[j]+deliver[j][-1] for j in active]
        if len(active)<9 and pending:
            possible.append(min(at[j] for j in pending))
        # Round event times up to a common graph cadence.
        now=max(now+38,38*int((min(possible)+37.9999999)//38))
    ms=max(admitted[j]+s[-1] for j,s in enumerate(deliver))
    ages=[admitted[j]-at[j] for j in range(48)]
    hits=sum(all(age+t<=500+i*100 for i,t in enumerate(seq)) for age,seq in zip(ages,deliver))
    return dict(seed=d["cfg"]["seed"],rep=r["rep"],arm=rule,ms=ms,hits=hits,rate=1000*hits/ms,
                late=sum(x>500 for x in ages),worst=max(ages),aged=sum(x>=1250 for x in ages))


def result(root):
    rows=[]
    for n in (85,86,87,89,90):
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert d["status"]=="ok"
        for r in d["runs"]:
            if r["arm"]=="rank9":
                rows.extend(simulate(d,r,rule) for rule in RULES)
    return rows


def table(rows):
    print("| 准入 | 达标 / 480 | 每秒达标 | 首次分配已超时 | 等待 ≥ 1250 ms | 最长等待 ms | 每批达标 / 96 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for rule in RULES:
        a=[x for x in rows if x["arm"]==rule]
        assert len(a)==10
        batch=" / ".join(str(a[i]["hits"]+a[i+1]["hits"]) for i in range(0,10,2))
        hits=sum(x["hits"] for x in a)
        print(f'| {rule} | {hits} | {1000*hits/sum(x["ms"] for x in a):.3f} | '
              f'{sum(x["late"] for x in a)} | {sum(x["aged"] for x in a)} | {max(x["worst"] for x in a):.1f} | {batch} |')


if __name__=="__main__":
    rows=result(Path(sys.argv[1]))
    if "--table" in sys.argv:
        table(rows)
    else:
        print(json.dumps(rows,indent=2))
