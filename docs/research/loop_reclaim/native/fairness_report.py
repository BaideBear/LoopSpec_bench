"""Select one quantum per policy on seeds 115/116. Never use validation to select."""
import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean

from audit_traffic import audit
from continuation_report import metric

FAMILIES=("urgent","slack","sany","sany+cap")
QUANTA=(2,3,4,5,6)
GRID={f"{m}@{q}/path" for m in FAMILIES for q in QUANTA}
IDENTITY=("inputs","ids","initial","base","work","reference","model","cohort","origins",
          "arrivals","stops","committed_only","pre_drop","cfg")


def group(r,d,idx):
    xs=[metric(r["times"][i],d["arrivals"][i]) for i in idx]
    return {k:(sum if k=="passed" else mean)(x[k] for x in xs)
            for k in ("first","second","third","finish","mean_token","worst","passed")}


def trials(path,match=None):
    d=json.loads(path.read_text())
    a=audit(path)
    assert a==json.loads(path.with_name(path.stem+"_audit.json").read_text())
    c=d["cfg"]
    if match is not None:
        prior=json.loads(match.read_text())
        for k in IDENTITY:
            assert prior[k]==d[k],k
    assert (c["initial"],c["hot"],c["cap"],c["committed"],c["stagger"])==(8,2,8,4,True)
    assert c["length"]==768 and c["tick_ms"]==40 and c["copy_ms"]==50
    assert d["repeats"]==2
    assert [r["arm"] for r in d["runs"]]==d["arms"]+d["arms"][::-1]
    groups={"hot":range(2),"old":range(2,8),"new":range(8,24)}
    values={k:[] for k in d["arms"]}
    for r in d["runs"]:
        name=r["arm"]
        v=a["per_run"][name][r["rep"]]
        row={k:v[k] for k in ("ms","wire_GB","mean_finish","count_500_750","worst_gap",
            "borrowers","max_visits","repeat_visits","preempt","quantum")}
        row["visits"]=v.get("visits",0)+v.get("extra",0)
        for label,idx in groups.items():
            row.update({label+"_"+k:x for k,x in group(r,d,idx).items()})
        assert sum(row[g+"_passed"] for g in groups)==row["count_500_750"]
        assert row["visits"]==row["borrowers"]+row["repeat_visits"]
        values[name].append(row)
    return d,a,values


def combine(rows):
    ms=sum(r["ms"] for r in rows)
    return dict(rate=1000*sum(r["count_500_750"] for r in rows)/ms,
                counts=[r["count_500_750"] for r in rows],
                **{k:mean(r[k] for r in rows) for k in rows[0]})


def rounded(row):
    return {k:round(v,5) if isinstance(v,float) else v for k,v in row.items()}


def rank(s):
    return (-s["rate"],s["old_finish"],s["wire_GB"],s["quantum"])


def plan(selected):
    q=selected["sany+cap"].split("@")[1].split("/")[0]
    names=[selected[m] for m in FAMILIES]
    names.extend(f"{m}@{q}/path" for m in
                 ("urgent","slack","sany","sany+once","sany+tail","sanyfull+cap"))
    names.extend(["urgent@4/path","sany@4/path"])
    return list(dict.fromkeys(names))


def build(root,last):
    assert last in (17,18,19,20)
    totals=dict(runs=0,outputs=0,swaps=0)
    seen=set()
    rows={m:[] for m in sorted(GRID)}
    result=dict(totals=totals,cases={})
    sources=None
    for i in range(17,last+1):
        path=root/f"traffic{i}.json"
        old=path.with_name(f"traffic{i-2}.json") if i<=18 else None
        d,a,values=trials(path,old)
        c=d["cfg"]
        assert c["seed"]==i+98 and c["pattern"]==("burst" if i%2 else "fast")
        assert c["backed"]==bool(i%2)
        assert not seen.intersection(d["inputs"])
        seen.update(d["inputs"])
        if sources is None:
            sources=d["sources"]
        assert d["sources"]==sources
        for k in totals:
            totals[k]+=a[k]
        summary={m:combine(v) for m,v in values.items()}
        case=dict(sha256=sha256(path.read_bytes()).hexdigest(),
                  arms={m:rounded(v) for m,v in summary.items()})
        result["cases"][path.stem]=case
        if i<=18:
            assert set(d["arms"])==GRID
            for k,v in values.items():
                rows[k].extend(v)
        else:
            assert d["arms"]==result["test_arms"]
            case["change"]=changes(summary,result["selected"],result["baseline"])
        if i==18:
            tune={m:combine(v) for m,v in rows.items()}
            selected={f:min((m for m in tune if m.split("@")[0]==f),key=lambda m:rank(tune[m]))
                      for f in FAMILIES}
            result.update(tune={m:rounded(v) for m,v in tune.items()},
                          selected=selected,test_arms=plan(selected),
                          baseline=min([selected["urgent"],selected["slack"]],key=lambda m:rank(tune[m])))
    result["distinct_inputs"]=len(seen)
    return result


def changes(summary,selected,baseline):
    result={}
    cap=selected["sany+cap"]
    for name in (selected["sany"],cap):
        ref=summary[baseline]
        keys=("rate","old_finish","old_mean_token","old_worst","new_finish","new_second",
              "mean_finish","wire_GB","ms","worst_gap")
        result[name+" vs "+baseline]={k:round(100*(summary[name][k]/ref[k]-1),4)
                                      if ref[k] else None for k in keys}
    return result


if __name__=="__main__":
    print(json.dumps(build(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
