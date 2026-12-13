"""Compare online service with fixed-clock token buffering. Cluster CPU only."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import p95
from continuation_report import metric
from suspend import ARMS,BASE
from suspend_pressure import choose


def buffer(times,pauses,policy):
    # Hold at most one token. Use a real clock, no faked confirmation.
    # The first token and the last token are always released immediately.
    # 'pause' is a hindsight diagnostic, not an implementable predictor.
    # 'immediate_hold' only delays an actually emitted in-buffer result.
    stamps=[list(ts) for ts in times]
    if policy=="one":
        for out,ts in zip(stamps,times):
            for i in range(1,len(ts)-1):
                out[i]=min(ts[i+1],ts[i]+375)
    elif policy=="on_switch":
        # A token sits at the publisher for up to 1 ms, releasing sooner
        # if another one is ready. A preemption within the 1 ms window
        # extends only that pending token's timer to 500 ms. Neither the
        # next vacancy nor a future model result is needed to set a timer.
        for out,ts in zip(stamps,times):
            for i in range(1,len(ts)-1):
                out[i]=min(ts[i+1],ts[i]+1)
        for p in pauses:
            j,k=p["id"],p["position"]-1
            ts=times[j]
            assert k>=2 and ts[k]==p["prior"]<=p["at"]
            if p["at"]<stamps[j][k]:
                stamps[j][k]=min(ts[k+1],ts[k]+500)
    elif policy=="pause":
        for p in pauses:
            j,k=p["id"],p["position"]-1
            ts=times[j]
            assert k>=2 and ts[k]==p["prior"]
            # Choose the optimal midpoint for the two gaps, and never
            # hurt an already valid sequence. At most one held result.
            if ts[k+1]-ts[k]>750:
                stamps[j][k]=max(ts[k],(ts[k-1]+ts[k+1])/2)
    elif policy=="immediate_hold":
        for p in pauses:
            if p["confirm"] is None:
                continue
            j,k=p["id"],p["position"]
            ts=times[j]
            assert ts[k]==p["confirm"]
            stamps[j][k]=min(ts[k+1],max(ts[k],p["prior"]+375))
    else:
        assert policy=="direct"
    for ts,out in zip(times,stamps,strict=True):
        assert ts[0]==out[0] and ts[-1]==out[-1] and out==sorted(out)
        assert all(a<=b<=c for a,b,c in zip(ts,out,ts[1:]))
    return stamps


def summarize(d,r,x,policy):
    stamps=buffer(r["times"],x["pauses"],policy)
    m=[metric(ts,a) for ts,a in zip(stamps,d["arrivals"],strict=True)]
    ok=[j for j,v in enumerate(m) if v["passed"]]
    wait=[t-u for ts,orig in zip(stamps,r["times"]) for t,u in zip(ts,orig)]
    old=[j for j in ok if j<8]
    paused=[p["id"] for p in x["pauses"]]
    newly=[v["finish"] for v in m[8:]]
    if policy=="direct":
        assert ok==x["passed"]
    return dict(ms=r["ms"],total=len(ok),ok=ok,old=len(old),new=len(ok)-len(old),
                late_gap=sum(v["worst"]>750 for v in m),late_first=len(x["late_first"]),
                worst=max(v["worst"] for v in m),old_finish=x["old_finish"],
                new_p95=p95(newly),wait_per_token=mean(wait),wait_count=sum(t>0 for t in wait),
                mean_visible=mean(t-a for ts,a in zip(stamps,d["arrivals"]) for t in ts),
                host=x["host"],device=x["d2d"],pauses=len(paused),
                deep=sum(p["depth"]==3 for p in x["pauses"]),
                issue=sum(p["confirm"] is not None for p in x["pauses"]),
                tokens=sum(d["work"]))


def combined(items):
    sec=sum(v["ms"] for v in items)/1000
    sums={k:sum(v[k] for v in items) for k in
          ("total","old","new","late_gap","late_first","pauses","deep","issue","wait_count","tokens")}
    averages={k:mean(v[k] for v in items) for k in ("ms","old_finish","new_p95","host","device")}
    weighted={k:sum(v[k]*v["tokens"] for v in items)/sums["tokens"] for k in ("mean_visible","wait_per_token")}
    return dict(**sums,**averages,**weighted,rate=sums["total"]/sec,tps=sums["tokens"]/sec,
                worst=max(v["worst"] for v in items))


def contrast(rows,left,right):
    a,b=rows[left],rows[right]
    return dict(net=a["total"]-b["total"],rate_pct=100*(a["rate"]/b["rate"]-1),
                tps_pct=100*(a["tps"]/b["tps"]-1),host_pct=100*(a["host"]/b["host"]-1),
                old_pct=100*(a["old_finish"]/b["old_finish"]-1),
                new_p95_pct=100*(a["new_p95"]/b["new_p95"]-1),
                mean_visible_delta=a["mean_visible"]-b["mean_visible"])


def report(root,last):
    out={}
    all_rows=defaultdict(lambda:defaultdict(list))
    matches=[]
    seen=set()
    questions=set()
    for n in range(1,63):
        d=json.loads((root/f"traffic{n:02}.json").read_text())
        seen.update(d["inputs"])
        questions.update(d["ids"])
    seeds=[129,130]+choose()
    for n in range(63,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        c=d["cfg"]
        assert c["seed"]==seeds[n-63] and not c["backed"] and c["hot"]==2
        assert c["n"]==12 and c["stagger"] and c["warm"]==12 and c["tick_ms"]==40
        assert c["horizon_ms"]==1800 and d["repeats"]==2
        assert (c["length"],c["copy_ms"])==((768,50) if n<65 else (1536,100))
        assert not seen.intersection(d["inputs"])
        seen.update(d["inputs"])
        repeated=len(questions.intersection(d["ids"]))
        questions.update(d["ids"])
        audit=json.loads((root/f"traffic{n}_audit.json").read_text())
        runs={}
        group="short" if n<65 else "pressure"
        for r in d["runs"]:
            rep=r["rep"]
            arm=r["arm"]
            x=audit["arms"][arm][rep]
            assert x["rep"]==rep and r["ms"]==x["ms"]
            labels=["direct"]
            if arm=="retain":
                labels+=["one","pause","on_switch"]
            if arm=="immediate":
                labels+=["immediate_hold"]
            for kind in labels:
                label=arm if kind=="direct" else kind
                v=summarize(d,r,x,kind)
                all_rows[group][label].append(v)
                runs.setdefault(rep,{})[label]=v
        for rep,l in sorted(runs.items()):
            for left,right in (("bridge","retain"),("bridge","immediate"),("pick_bridge","pick_retain"),
                               ("bridge","one"),("bridge","pause"),("bridge","on_switch"),("bridge","immediate_hold")):
                a,b=l[left],l[right]
                def route(key):
                    name={"pause":"retain","one":"retain","on_switch":"retain","immediate_hold":"immediate"}.get(key,key)
                    z=audit["arms"][name][rep]
                    return z["admissions"],[(p["id"],p["position"],p["guest"]) for p in z["pauses"]]
                matches.append(dict(batch=n,rep=rep,left=left,right=right,same_route=route(left)==route(right),
                                    gained=sorted(set(a["ok"])-set(b["ok"])),
                                    lost=sorted(set(b["ok"])-set(a["ok"]))))
        out[n]=dict(questions_seen=repeated,
                    passed={k:[v[k]["total"] for v in runs.values()] for k in runs[0]})
    summary={k:{name:combined(values) for name,values in v.items()} for k,v in all_rows.items()}
    pairs=[("bridge",k) for k in [BASE,"whole","path","retain","immediate","one","pause","on_switch","immediate_hold"]]
    pairs+=[("pick_bridge","pick_retain"),("pick_bridge","bridge"),("retain","path")]
    comparisons={k:{left+" vs "+right:contrast(rows,left,right) for left,right in pairs}
                 for k,rows in summary.items()}
    return dict(histories=len(seen),batches=out,summary=summary,comparisons=comparisons,matches=matches)


def table(result):
    for group,rows in result["summary"].items():
        print("## "+("原定到达序列" if group=="short" else "刻意选取的长请求压力条件"))
        print()
        print("| 方法 | 原有达标 | 新到达标 | 首项违约 | 间隔违约 | 每秒达标 | token/s | 主机 GB | 设备内 GB | 最大间隔 ms | 平均交付 ms |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key in (*ARMS,"one","pause","on_switch","immediate_hold"):
            x=rows[key]
            name="order" if key==BASE else key
            if key not in ARMS:
                name+="（回放）"
            print(f'| {name} | {x["old"]} | {x["new"]} | {x["late_first"]} | {x["late_gap"]} | '
                  f'{x["rate"]:.3f} | {x["tps"]:.1f} | {x["host"]/1e9:.2f} | {x["device"]/1e9:.2f} | '
                  f'{x["worst"]:.0f} | {x["mean_visible"]:.1f} |')
        if group=="short" and "pressure" in result["summary"]:
            print()


if __name__=="__main__":
    result=report(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(result)
    else:
        print(json.dumps(result,indent=2))
