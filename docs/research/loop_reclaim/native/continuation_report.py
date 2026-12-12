"""Audit finite arrival traces by fixed request IDs, including the third delivery."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit,paths_by_session


def metric(t,arrival):
    gaps=[b-a for a,b in zip(t,t[1:])]
    assert len(t)>=4 and min(gaps)>=0
    a,b,c,d=[v-arrival for v in t[:4]]
    return dict(first=a,second=b,third=c,fourth=d,finish=t[-1]-arrival,
                mean_token=mean(t)-arrival,gap12=gaps[0],gap23=gaps[1],
                worst=max(gaps),max_wait=max(a,*gaps),
                late_first=int(a>500),late12=int(gaps[0]>750),
                late23=int(gaps[1]>750),late_rest=int(max(gaps[2:])>750),
                passed=int(a<=500 and max(gaps)<=750))


def waiting(d,r):
    """Measure potential one-band renewals at ordinary preemption decisions."""
    n,cap=d["cfg"]["initial"],d["cfg"]["cap"]
    paths=paths_by_session(n,cap,r["events"])
    own=list(range(n))+[-1]*(cap-n)
    count=deep=close=eligible=0
    for now,changes,pending,_,_,rows,_ in r["events"]:
        assert not pending
        for i,b in changes:
            old=own[i]
            done=[ms for ms in r["times"][b] if ms<=now]
            if done and old>=0 and r["times"][old][-1]>now:
                count+=1
                if paths[b][0][0]==3:
                    deep+=1
                    slack=done[-1]+750-now
                    close+=int(slack<200)
                    eligible+=int(slack<=3*d["cfg"]["tick_ms"]+2*d["cfg"]["copy_ms"]
                                  and 4<=len(done)<=d["work"][b]-3)
            own[i]=b
        for i,p,_ in rows:
            assert paths[own[i]].popleft()==p
    return dict(returns=count,r24=deep,under200=close,eligible=eligible)


def renewals(d,r):
    """Replay the next *ordinary* resumption following an actual loan."""
    n,cap=d["cfg"]["initial"],d["cfg"]["cap"]
    paths=paths_by_session(n,cap,r["events"])
    own=list(range(n))+[-1]*(cap-n)
    guests=set()
    counts=[0]*4
    late=[0]*4
    all_late=[0]*4
    for now,changes,pending,_,_,rows,_ in r["events"]:
        assert not pending
        for i,b,*tags in changes:
            times=r["times"][b]
            done=[ms for ms in times if ms<=now]
            next_ts=times[len(done)]
            depth=paths[b][0][0]
            missed=bool(done and next_ts-done[-1]>750)
            all_late[depth]+=int(missed)
            if b in guests:
                counts[depth]+=1
                late[depth]+=int(missed)
                guests.remove(b)
            if tags and tags[0] in ("visit","next"):
                guests.add(b)
            own[i]=b
        for i,p,_ in rows:
            assert paths[own[i]].popleft()==p
    assert not guests
    return dict(reentry=counts,late_reentry=late,late_at_admission=all_late)


def metrics(d,verified):
    n=d["cfg"]["initial"]
    size=len(d["arrivals"])
    groups=dict(initial=range(n),new=range(n,size),all=range(size))
    summaries={}
    per_id={}
    for arm in d["arms"]:
        rows=sorted([row for row in d["runs"] if row["arm"]==arm],key=lambda r:r["rep"])
        assert [r["rep"] for r in rows]==list(range(d["repeats"]))
        samples=[[metric(t,a) for t,a in zip(row["times"],d["arrivals"],strict=True)]
                 for row in rows]
        for r,v in zip(samples,verified["per_run"][arm],strict=True):
            assert sum(x["passed"] for x in r)==v["count_500_750"]
        ids=[{k:mean(x[k] for x in repeat) for k in repeat[0]}
             for repeat in zip(*samples,strict=True)]
        per_id[arm]=ids
        summary={}
        for group,indices in groups.items():
            summary[group]={k:round((sum if k.startswith("late") or k=="passed" else mean)
                                   (ids[i][k] for i in indices),4) for k in ids[0]}
        summaries[arm]=summary
    deltas={}
    for arm in d["arms"]:
        for control in ("urgent/path","series/head2","fulltwo/head2","pairone/head2",
                        "fullrenew/path","anyrenew/path","slack/path","sfull/path","sanyfull/path"):
            if control==arm or control not in per_id:
                continue
            stats={}
            for key in ("first","second","third","fourth","finish","mean_token","worst"):
                xs=[per_id[arm][i][key]-per_id[control][i][key] for i in groups["new"]]
                stats[key]=dict(ms=round(mean(xs),4),earlier=sum(x<0 for x in xs))
            deltas[arm+" vs "+control]=stats
    pressure=[waiting(d,r) for r in d["runs"] if r["arm"]=="urgent/path"]
    followup={name:[renewals(d,r) for r in d["runs"] if r["arm"]==name]
              for name in d["arms"] if name.endswith("/path")}
    contrasts={}
    candidate="sany/path"
    if candidate in summaries:
        by_arm={name:sorted([r for r in d["runs"] if r["arm"]==name],key=lambda x:x["rep"])
                for name in d["arms"]}
        def rate(arm,f,g):
            rates=[]
            for r in by_arm[arm]:
                ok=sum(t[0]-a<=f and all(b-x<=g for x,b in zip(t,t[1:]))
                       for a,t in zip(d["arrivals"],r["times"],strict=True))
                rates.append(ok*1000/r["ms"])
            return mean(rates)
        for control in ("urgent/path","slack/path","anyrenew/path","sanyfull/path","series/head2"):
            if control not in summaries:
                continue
            delta={}
            per_run=verified["per_run"]
            for key in ("good_500_750","ms","mean_finish","hot","wire_GB","worst_gap"):
                paired=zip(per_run[candidate],per_run[control],strict=True)
                xs=[100*(u[key]/v[key]-1) if v[key] else None for u,v in paired]
                delta[key]=round(mean(xs),4) if None not in xs else None
            grid=[rate(candidate,f,g)-rate(control,f,g)
                  for f in range(400,601,50) for g in range(500,1001,25)]
            contrasts[control]=dict(change_pct=delta,rate_wins=sum(x>0 for x in grid),
                                    rate_ties=grid.count(0),rate_losses=sum(x<0 for x in grid))
    return dict(arms=summaries,new_differences=deltas,urgent_waiting=pressure,
                followup=followup,sany_vs=contrasts)


def report(paths):
    inputs=set()
    same={}
    cases={}
    for path in paths:
        d=json.loads(path.read_text())
        verified=audit(path)
        assert verified==json.loads(path.with_name(path.stem+"_audit.json").read_text())
        c=d["cfg"]
        key=(c["seed"],c["length"],c["warm"],c["initial"],c["hot"],c.get("stagger",False),c.get("committed",0))
        row=[d[k] for k in ("model","cohort","inputs","ids","work","base","reference","initial")]
        assert same.setdefault(key,row)==row
        inputs.update(d["inputs"])
        n=c["initial"]
        cases[path.stem]=dict(sha256=sha256(path.read_bytes()).hexdigest(),
            eligible=sum(p[:2]==[3,2] for p in d["initial"][n:]),
            runs=verified["runs"],outputs=verified["outputs"],swaps=verified["swaps"],
            **metrics(d,verified))
    return dict(unique_histories=len(inputs),cases=cases)


if __name__=="__main__":
    print(json.dumps(report([Path(p) for p in sys.argv[1:]]),indent=2))
