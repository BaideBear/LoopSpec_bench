"""Audit unfiltered trials against the frozen runtime and quantify who met each SLO."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

from audit_band import audit
from band_report import compare,summarize
from band_tables import headers,row,short
from continuation_report import metric
from joint_report import trace
from relay import BASE

CASES={55:(125,"burst"),56:(126,"fast")}
ARMS=(*BASE,"prefetch","protect","joint","joint_fifo")
PRIMARY="joint_fifo"
PAIRS=[(PRIMARY,k) for k in (BASE[1],BASE[0],"prefetch","protect","joint")]+[("joint","protect")]


def cohort(d,j):
    if j<8:
        return "resident"
    if j in d["committed_only"]:
        return "committed"
    return "R"+str(d["initial"][j][0]*8)


def ingest(root,num,reference,seen,queries):
    p=root/f"traffic{num}.json"
    d=json.loads(p.read_bytes())
    c=d["cfg"]
    seed,pattern=CASES[num]
    assert c==dict(seed=seed,pattern=pattern,length=1536,warm=12,n=12,initial=8,hot=2,cap=8,
                   stagger=True,backed=pattern=="burst",committed=4,tick_ms=40,copy_ms=100)
    assert d["arms"]==list(ARMS) and d["repeats"]==2
    for k in ("model","cohort","device","torch","triton","sources"):
        assert d[k]==reference[k],k
    for k in ("prefix","private","rows","slots","extra_tail","final_band","extra_indices","extra_routes"):
        assert d["allocation"][k]==reference["allocation"][k]
    info=dict(digest=sha256(p.read_bytes()).hexdigest(),peak=d["peak"],seed=seed,pattern=pattern,
              history_overlap=len(seen.intersection(d["inputs"])),query_overlap=len(queries.intersection(d["ids"])),
              histories=len(d["inputs"]),groups=Counter(cohort(d,j) for j in range(len(d["inputs"]))))
    seen.update(d["inputs"])
    queries.update(d["ids"])
    a=audit(p)
    assert a==json.loads((root/f"traffic{num}_audit.json").read_text())
    info.update(runs=a["runs"],outputs=a["outputs"])
    return d,a,info


def breakdown(d,r,s):
    z=trace(d,r,s)
    rows=[]
    root={w["root"] for w in z["witnesses"]}
    resumed={j for w in z["witnesses"] for j in w["returns"]}
    assert not root.intersection(resumed)
    for j,(t,at) in enumerate(zip(r["times"],d["arrivals"],strict=True)):
        m=metric(t,at)
        assert m["passed"]==s["times"][j]
        role="verify" if j in root else "resume" if j in resumed else "other"
        rows.append(dict(id=j,group=cohort(d,j),role=role,early=str(j) in z["early"],
                         **{k:m[k] for k in ("passed","first","gap12","worst","finish")}))
    return dict(events=z["witnesses"],stats=z["counts"],rows=rows)


def analyze(batches):
    runs=defaultdict(list)
    stats=defaultdict(Counter)
    groups=defaultdict(lambda:defaultdict(Counter))
    per_run=defaultdict(list)
    points=defaultdict(Counter)
    detail={}
    for n,(d,a,info) in batches.items():
        detail[n]={}
        for k,ss in a["arms"].items():
            runs[k].extend(ss)
            detail[n][k]=[]
            for r in d["runs"]:
                if r["arm"]!=k:
                    continue
                data=breakdown(d,r,ss[r["rep"]])
                detail[n][k].append(data)
                stats[k].update(data["stats"])
                for item in data["rows"]:
                    groups[k][item["group"]].update(total=1,passed=item["passed"])
        for left,right in PAIRS:
            label=left+" vs "+right
            comparison,grid=compare(d,a,left,right)
            for point,(x,y) in grid.items():
                points[label][point,0]+=x
                points[label][point,1]+=y
            for rep in range(2):
                u,v=[a["arms"][k][rep] for k in (left,right)]
                changes=[]
                for t,j,_,outcome in comparison["changes"]:
                    if t!=rep:
                        continue
                    who=detail[n][left][rep]["rows"][j]
                    changes.append(dict(id=j,group=who["group"],role=who["role"],outcome=outcome))
                pct=100*((u["passed"]/u["ms"])/(v["passed"]/v["ms"])-1)
                per_run[label].append(dict(batch=n,rep=rep,rate_pct=pct,changes=changes))
    arms={k:dict(**summarize(runs[k]),stats=stats[k],groups=groups[k]) for k in ARMS}
    pairs={}
    for left,right in PAIRS:
        label=left+" vs "+right
        x,y=arms[left],arms[right]
        series=per_run[label]
        changes=[c for t in series for c in t["changes"]]
        counts=Counter(c["outcome"] for c in changes)
        assert x["passed"]-y["passed"]==counts["won"]-counts["lost"]
        v=points[label]
        grid={p for p,_ in v}
        assert len(grid)==105
        sweep=Counter("win" if v[p,0]*y["ms"]>v[p,1]*x["ms"] else
                      "loss" if v[p,0]*y["ms"]<v[p,1]*x["ms"] else "tie" for p in grid)
        delta={k:100*(x[k]/y[k]-1) for k in ("rate","ms","avg","old_finish","hot_finish","new_first",
                                             "new_second","new_p95","host_bytes")}
        pairs[label]=dict(delta=delta,counts=counts,per_run=series,grid=sweep,
                          by_group=Counter(c["group"]+"_"+c["outcome"] for c in changes),
                          by_role=Counter(c["role"]+"_"+c["outcome"] for c in changes))
    return dict(arms=arms,pairs=pairs),detail


def report(root,last):
    assert last in CASES
    seen=set()
    queries=set()
    for n in range(1,55):
        source=json.loads((root/f"traffic{n:02}.json").read_text())
        seen.update(source["inputs"])
        queries.update(source["ids"])
    assert len(seen)==432
    batches={}
    cases={}
    for num in range(55,last+1):
        batches[num]=ingest(root,num,source,seen,queries)
        case,_=analyze({num:batches[num]})
        cases[num]=dict(**batches[num][2],**case)
    combined,traces=analyze(batches)
    return dict(primary=PRIMARY,known_histories=len(seen),cases=cases,combined=combined,traces=traces)

def table(doc):
    out=["# 未筛选的两种到达负载","",
         "[事先确定的方案](holdout.md) · [逐请求结果与配对](holdout_report.json) · [复算](holdout_report.py)","",
         "每轮 24 条会话，首项时限 500 ms，后续任一间隔最多 750 ms。每秒达标按各轮总达标数除以总秒数。"
         "主机与设备内传输为每轮 GB，其余时间为 ms。原有完成只计 6 条非保护流。新到 P95 按轮计算后平均。",""]
    for n,v in [*doc["cases"].items(),("合并",doc["combined"])]:
        if n=="合并":
            if len(doc["cases"])==1:
                continue
            out.extend(["## 合并",""])
        else:
            out.extend([f'## [第 {n} 批](traffic{n}.json) · [审计](traffic{n}_audit.json)',"",
                 f'种子 {v["seed"]}，{v["pattern"]}。24 份历史中完整输入重合 {v["history_overlap"]} 份，'
                 f'题号重合 {v["query_overlap"]} 个。计时内 {v["outputs"]} 个输出。',""])
        out.extend(headers("策略 各轮达标 每秒达标 排空 主机传输 设备交接 原有完成 保护流完成 新到第一项 新到第二项 新到P95完成".split()))
        for k,s in v["arms"].items():
            out.append(row(short(k),"、".join(map(str,s["counts"])),f'{s["rate"]:.3f}',round(s["ms"]),
                           *(f"{s[j]/1e9:.2f}" for j in ("host_bytes","d2d_bytes")),
                           *(round(s[j]) for j in ("old_finish","hot_finish","new_first","new_second","new_p95"))))
        out.append("")
        out.extend(headers("配对 每秒达标 主机传输 原有完成 新到P95完成 挽回/失约 同一步参与者得/失".split()))
        for key,p in v["pairs"].items():
            out.append(row(" 对 ".join(map(short,key.split(" vs "))),
                           *(f'{p["delta"][j]:+.2f}%' for j in ("rate","host_bytes","old_finish","new_p95")),
                           " / ".join(str(p["counts"].get(z,0)) for z in ("won","lost")),
                           " / ".join(str(sum(p["by_role"].get(r+"_"+z,0) for r in ("resume","verify")))
                                      for z in ("won","lost"))))
        out.extend(["","最后一列只统计左侧策略中曾在同一个调度步重入或完成暂存确认的请求。属于事后分组，不能单独解释因果。",""])
    out.extend(["## 全部观测按恢复状态分组","",
                "分子为达标数，分母为观察次数。相同输入重复计时两次。R0 保留完整检查点但根深度为零，单列仅保存已确认状态的请求。",""])
    keys=["resident","committed","R0","R8","R16","R24"]
    out.extend(headers(["策略","原有","仅已确认",*keys[2:],"提前服务","第二项间隔超时","同一步次数","同一步重入达标/总数","同一步确认达标/总数"]))
    for k,a in doc["combined"]["arms"].items():
        g=a["groups"]
        out.append(row(short(k),*(f'{g[j]["passed"]}/{g[j]["total"]}' if j in g else "—" for j in keys),
                       *(a["stats"].get(z,0) for z in ("early","late12","joint")),
                       *(f'{a["stats"].get(x,0)}/{a["stats"].get(y,0)}' for x,y in (("parallel_met","parallel_returns"),("joint_met","joint")))))
    out.extend(["","第二项间隔超时只统计提前服务者。一次同一步事件至少有一次完整槽重入和一次暂存确认。",""])
    return "\n".join(out)


if __name__=="__main__":
    root=Path(sys.argv[1])
    result=report(root,int(sys.argv[2]))
    if sys.argv[3:]==["--table"]:
        assert json.loads(json.dumps(result))==json.loads((root/"holdout_report.json").read_text())
        print(table(result),end="")
    else:
        assert len(sys.argv)==3
        print(json.dumps(result,indent=2))
