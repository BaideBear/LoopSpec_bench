"""Attribute matched outcomes to the timing of a single partial verification."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from audit_band import audit
from band_report import summarize,compare
from band_tables import row,short,headers
from continuation_report import metric
from fairness_report import IDENTITY
from holdout_report import cohort
from relay import BASE,FIFO

ARMS=(*BASE,"prefetch","ticket","on_admit","next_graph","joint_fifo")
MAIN="joint_fifo"
CONTROLS=("ticket","next_graph","on_admit",BASE[1],BASE[0],"prefetch")
KEYS=("ms","rate","new_first","new_second","new_p95","old_finish","hot_finish","host_bytes")


def load_case(root,n):
    file=root/f"traffic{n}.json"
    d=json.loads(file.read_bytes())
    ref=json.loads((root/f"traffic{n-4}.json").read_text())
    for field in (*IDENTITY,"device","triton","torch"):
        assert d[field]==ref[field],field
    for field in ("slots","rows","prefix","private","final_band","extra_tail","extra_indices","extra_routes"):
        assert d["allocation"][field]==ref["allocation"][field]
    assert set(d["sources"])==set(ref["sources"])
    assert {k for k,v in d["sources"].items() if ref["sources"][k]!=v}=={"relay.py"}
    assert d["repeats"]==2 and d["arms"]==list(ARMS)
    a=audit(file)
    assert a==json.loads((root/f"traffic{n}_audit.json").read_text())
    return d,a,sha256(file.read_bytes()).hexdigest()


def events(d,r,proof):
    name=r["arm"]
    facts={}
    counts=Counter()
    observed={}
    for idx,j,effect in r["decisions"]:
        t,changes,_,_,_,rows,end=r["events"][idx]
        first,second=r["times"][j][:2]
        prior=[q for _,q,op in changes if op=="resume"]
        stats=metric(r["times"][j],d["arrivals"][j])
        facts.setdefault(j,[]).append(dict(step=idx,when=t,decision=effect,returns=prior,
                                         visible=end,first=first,second=second,passed=stats["passed"]))
        assert effect=="verify" or first>end
        if effect=="verify":
            assert first==end and j in proof["advanced"]
        else:
            assert j not in proof["advanced"] or effect=="delay"
        if effect=="delay":
            assert prior and name=="next_graph"
        if effect=="reserve":
            assert name=="ticket" or name=="on_admit" and prior
        if prior:
            counts["conflicts"]+=1
            counts["conflict_met"]+=stats["passed"]
        counts[effect]+=1
    selections=[]
    admission=[]
    for now,changes,*_ in r["events"]:
        for slot,j,op in changes:
            if op=="select":
                selections.append(j)
            else:
                admission.append(j)
                observed[j]=now
    assert sorted(admission)==list(range(8,len(d["work"])))
    assert selections==list(dict.fromkeys(selections))
    assert counts["verify"]==len(proof["advanced"])
    for j,ds in facts.items():
        assert len(ds)<=2
        if len(ds)==2:
            assert [v["decision"] for v in ds]==["delay","verify"]
        if j in proof["advanced"]:
            assert r["times"][j][0]<=observed[j]
        else:
            assert observed[j]<r["times"][j][0]
    if name=="ticket":
        assert not proof["advanced"] and not r["displaced"]
    if name=="on_admit":
        assert r["stats"].get("joint",0)==0
    counts.update(rotations=len(proof["rotated"]),clean=r["stats"].get("clean_reuse",0),
                  early_met=sum(proof["times"][j] for j in proof["advanced"]))
    return dict(counts=counts,decisions=facts,admission=admission,selections=selections)


def prefix_match(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def pair(d,a,k,rep,traces,changes):
    rows={r["arm"]:r for r in d["runs"] if r["rep"]==rep}
    v,w=(a["arms"][m][rep] for m in (MAIN,k))
    m=traces[MAIN][rep]
    common={}
    if k in FIFO:
        alt=traces[k][rep]
        for z in ("selections","admission"):
            common[z+"_identical"]=int(m[z]==alt[z])
            common[z+"_prefix"]=prefix_match(m[z],alt[z])
    delta=[]
    for repeat,j,_,kind in changes:
        if repeat!=rep:
            continue
        rec=dict(id=j,group=cohort(d,j),kind=kind)
        for label,arm in (("trial",MAIN),("control",k)):
            x=metric(rows[arm]["times"][j],d["arrivals"][j])
            rec[label]={z:x[z] for z in ("first","gap12","worst","finish","passed")}
        rec["margin"]=min(min(abs(t["first"]-500),abs(t["worst"]-750))
                          for t in (rec["trial"],rec["control"]))
        rec["early"]=int(j in v["advanced"])
        rec["conflict"]=int(any(q["returns"] for q in m["decisions"].get(j,[])))
        rec["same_rank"]=int(m["admission"].index(j)==alt["admission"].index(j)) if k in FIFO and j>=8 else None
        delta.append(rec)
    pct=100*((v["passed"]/v["ms"])/(w["passed"]/w["ms"])-1)
    return dict(order=common,rate_pct=pct,changed=delta)


def collect(batches,controls=CONTROLS):
    runs=defaultdict(list)
    tests=defaultdict(list)
    merged=defaultdict(Counter)
    grid=defaultdict(Counter)
    cases={}
    for n,(d,a,digest) in batches.items():
        traces={}
        for k,records in a["arms"].items():
            runs[k].extend(records)
            if k not in FIFO:
                continue
            traces[k]=[events(d,r,records[r["rep"]]) for r in d["runs"] if r["arm"]==k]
            for t in traces[k]:
                merged[k].update(t["counts"])
        cases[n]=dict(runs=a["runs"],outputs=a["outputs"],sha256=digest,
                      arms={k:summarize(v) for k,v in a["arms"].items()},traces=traces)
        for k in controls:
            c,sweep=compare(d,a,MAIN,k)
            for point,(x,y) in sweep.items():
                grid[k][point,0]+=x
                grid[k][point,1]+=y
            tests[k].extend(dict(batch=n,rep=i,**pair(d,a,k,i,traces,c["changes"])) for i in range(2))
    arms={k:summarize(v) for k,v in runs.items()}
    pairs={}
    x=arms[MAIN]
    for k,rows in tests.items():
        y=arms[k]
        by=Counter()
        for r in rows:
            by.update({z:v for z,v in r["order"].items() if z.endswith("identical")})
            for item in r["changed"]:
                kind=item["kind"]
                by[kind]+=1
                by[item["group"]+"_"+kind]+=1
                if item["margin"]>=25:
                    by["far_"+kind]+=1
                for role in ("early","conflict","same_rank"):
                    if item[role]:
                        by[role+"_"+kind]+=1
        assert x["passed"]-y["passed"]==by["won"]-by["lost"]
        g=grid[k]
        pts={p for p,_ in g}
        assert len(pts)==105
        sweep=Counter("win" if g[p,0]*y["ms"]>g[p,1]*x["ms"] else
                      "loss" if g[p,0]*y["ms"]<g[p,1]*x["ms"] else "tie" for p in pts)
        pairs[k]=dict(delta={z:100*(x[z]/y[z]-1) for z in KEYS},counts=by,sweep=sweep,details=rows)
    return dict(cases=cases,arms=arms,counts=merged,pairs=pairs)


def report(root,last):
    assert 57<=last<=60
    data={n:load_case(root,n) for n in range(57,last+1)}
    assert all(d["sources"]==data[57][0]["sources"] for d,_,_ in data.values())
    return {name:collect({i:data[i] for i in indices if i<=last})
            for name,indices in (("selected",(57,58)),("previous_holdout",(59,60))) if indices[0]<=last}


def table(doc):
    out=["# 提前确认与仅登记排队次序的对照","",
         "[设计与复现](issue.md) · [逐请求对照](issue_report.json) · [配对程序](issue_report.py)","",
         "每个负载 24 条会话各运行两次。首项等待至多 500 ms，之后任一间隔至多 750 ms。"
         "时间单位为 ms，主机传输和设备内交接为每轮 GB。每秒达标为总达标数除以总排空秒数。",""]
    for label,part in doc.items():
        out+=["## "+("先前选出的冲突负载" if label=="selected" else "先前登记的两个种子"),""]
        out+=headers("批次 方案 各轮达标 每秒达标 排空 主机传输 设备交接 原有完成 新到第二项 新到P95完成".split())
        for n,entry in [*part["cases"].items(),("合计",part)]:
            if n=="合计" and len(part["cases"])<2:
                continue
            for k,x in entry["arms"].items():
                out.append(row(n if n=="合计" else f"[{n}](traffic{n}.json)",short(k),
                               "、".join(map(str,x["counts"])),f'{x["rate"]:.3f}',round(x["ms"]),
                               *(f'{x[z]/1e9:.2f}' for z in ("host_bytes","d2d_bytes")),
                               *(round(x[z]) for z in ("old_finish","new_second","new_p95"))))
        out+=["","以下各项均为 joint_fifo 相对该行方案的变化。相同序列按完整轮次计数。",""]
        out+=headers("对照 每秒达标 主机传输 原有完成 新到P95完成 得/失 至少25ms得/失 选人相同 入场相同".split())
        for k,p in part["pairs"].items():
            c=p["counts"]
            out.append(row(short(k),*(f'{p["delta"][j]:+.2f}%' for j in ("rate","host_bytes","old_finish","new_p95")),
                           *(" / ".join(str(c.get(z+t,0)) for t in ("won","lost")) for z in ("","far_")),
                           *(f'{c.get(z+"_identical",0)}/{len(p["details"])}' if k in FIFO else "—"
                             for z in ("selections","admission"))))
        out+=["","两边的首项等待和最大停顿均离对应门槛至少 25 ms 时才计入该列。原有完成只计六条非保护会话。",""]
        out+=headers("方案 确认 其中达标 预留 延后 轮换 无需写回 冲突决策 其中达标".split())
        for k,s in part["counts"].items():
            out.append(row(k,*(s.get(z,0) for z in ("verify","early_met","reserve","delay","rotations","clean",
                                                       "conflicts","conflict_met"))))
        out+=["","冲突决策包括当次有已交付首项的其他请求重入的暂存区决策。ticket 始终没有这样的重入者。",""]
    return "\n".join(out)


if __name__=="__main__":
    root=Path(sys.argv[1])
    doc=report(root,int(sys.argv[2]))
    if sys.argv[3:]==["--table"]:
        assert json.loads(json.dumps(doc))==json.loads((root/"issue_report.json").read_text())
        print(table(doc),end="")
    else:
        assert len(sys.argv)==3
        print(json.dumps(doc,indent=2))
