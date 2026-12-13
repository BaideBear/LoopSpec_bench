"""Replay host choices only. No device speed or actual counterfactual SLO claim."""
from bisect import bisect_left,bisect_right
import json
from pathlib import Path
import sys

from cutoff_policy import Dispatch,Job,POLICIES
from eot_inputs import digest
from gate_envelope import earliest
from wire_live_audit import audit_row,sizes


def replay(data,r,policy,tick=40.,pacing="floor"):
    assert pacing in ("floor","fluid","service")
    rate=r["rate"]
    assert rate==20
    observed=r["issues"]
    jobs=[Job(*row[:4]) for row in r["transfers"]]
    sizes={job.key:job.size for job in jobs}
    slot={job.key:i for i,job in enumerate(jobs)}
    assert len(sizes)==len(slot)==len(observed)==80
    sched=Dispatch(policy,rate,tick)
    due=prev=0.
    starts={}
    finish={}
    chosen=[]
    sent=0
    arrivals=data["arrivals"]
    for i,(_,base,_,_) in enumerate(observed):
        # floor uses the same release for each issue opportunity in
        # physical order. All reorderings also pay their own byte charges.
        # The fluid case drops those release floors for EVERY policy.
        now=max(due,base if pacing!="fluid" else 0.)
        if not sched.queue:
            now=max(now,observed[sent][0])
        while sent<len(jobs) and observed[sent][0]<=now:
            job=jobs[sent]
            j=job.user
            if job.band==-1:
                sched.admit(j,data["initial"][j],arrivals[j],{b:sizes[j,b] for b in range(-1,4)})
            sched.accept(job)
            sent+=1
        q,bypassed=sched.pop(now)
        due=now+q.size/(1e6*rate)
        starts[q.key]=now
        row=r["transfers"][slot[q.key]]
        # Secondary sensitivity: reuse observed individual durations with
        # no device overlap across transactions. Never used by the policy.
        prev=max(now,prev)+row[-1]-row[-2]
        finish[q.key]=prev if pacing=="service" else now
        chosen.append([*q.key,now,bypassed])
        if policy=="fifo" and pacing!="fluid":
            assert q==jobs[i] and abs(now-base)<1e-4
    assert not sched.queue and len(starts)==80
    graphs=[(s,e) for s,users,done,moves,rows,e,m in r["events"] if any(k for j,l,p,k in rows)]
    graph_ends=[e for s,e in graphs]
    clock=[s if pacing=="service" else e for s,e in graphs]
    records=[]
    for j in range(8,24):
        p=data["initial"][j]
        a=arrivals[j]
        ready={b:bisect_left(clock,finish[j,b])+1 for b in range(4)}
        y=earliest(p,len(data["reference"][j]),ready)
        times=r["times"][j]
        # Right censor after the last graph. Count only impossible
        # deadlines, granting all remaining compute slots for free.
        gaps=[k for k,step in enumerate(y) if (t:=a+500+100*k)<=graph_ends[-1]
              and step>bisect_right(graph_ends,t)]
        delivery=sum(step>bisect_right(graph_ends,t) for step,t in zip(y,times,strict=True))
        if policy=="fifo" and pacing=="floor":
            assert not delivery
        records.append(dict(user=j,ready=ready,first_impossible=gaps[0] if gaps else None,
                           behind=delivery,launch=max(starts[j,b] for b in range(4))-a,
                           root=starts[j,p[0]]-a,first_step=y[0]))
    return dict(policy=policy,format=r["policy"],pacing=pacing,tick=tick,
        bytes=sum(sizes.values()),overtakes=sum(z[3]>0 for z in chosen),
        impossible=[x["user"] for x in records if x["first_impossible"] is not None],
        behind=sum(x["behind"] for x in records),max_last=max(x["launch"] for x in records),
        mean_root=sum(x["root"] for x in records)/16,last=chosen[-1][2],
        order=chosen,per_user=records)


def analyze(root,tag):
    f=root/(tag+".json")
    d=json.loads(f.read_text())
    audit=json.loads((root/(tag+"_audit.json")).read_text())
    assert d["status"]=="ok" and digest(f)==audit["sha256"]
    sz=sizes(d)
    vals=[]
    for r,x in zip(d["runs"],audit["samples"],strict=True):
        if r["policy"] not in ("kv","exp","delta") or r["rate"]!=20:
            continue
        assert json.loads(json.dumps(audit_row(d,r,sz)))==x
        for pacing in ("floor","fluid","service"):
            for tick in (30.,40.,50.):
                for p in POLICIES:
                    vals.append(replay(d,r,p,tick,pacing))
    assert len(vals)==3*3*3*len(POLICIES)
    return dict(tag=tag,sha256=audit["sha256"],rows=vals)


if __name__=="__main__":
    reports=[analyze(Path(sys.argv[1]),t) for t in sys.argv[2:]]
    print(json.dumps(reports,separators=(",",":")))
