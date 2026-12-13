"""Which failures can faster handoffs reach if binding times stay fixed?"""
from collections import Counter
import json
from pathlib import Path
import sys

from audit_mapped import ARMS


def inspect(d,r,x):
    assert x["arm"]==r["arm"] and x["rep"]==r["rep"]
    first={}
    full={}
    for t,ops,*_ in r["events"]:
        for _,j,act in ops:
            if act=="bind":
                first.setdefault(j,t)
            if act in ("admit","reserved","enter"):
                assert j not in full
                first.setdefault(j,t)
                full[j]=t
    assert list(full)==x["admitted"] and sorted(first)==sorted(full)==list(range(8,48))
    rows=[]
    for j in range(8,48):
        a=d["arrivals"][j]
        tt=x["times"][j-8]
        assert [t-a for t in r["times"][j]]==tt
        binds=[e for e in x["trace"] if e["new"]==j]
        early=any("early" in e for e in binds)
        assert first[j]==min([full[j]]+[e["at"] for e in binds])
        assert a<=first[j]<=r["times"][j][0]
        assert early==(r["times"][j][0]<full[j] or
                       (r["times"][j][0]==full[j] and early))
        slack=[500+100*k-t for k,t in enumerate(tt)]
        passed=j in x["passed"]
        assert passed==(min(slack)>=0)
        # Even advancing every output to the first scheduler decision
        # cannot rescue a stream already late at that point.
        ready=first[j]-a
        assert not passed or ready<=500
        rows.append(dict(id=j,depth=d["initial"][j][0]*8,wait=ready,full=full[j]-a,
                         first=tt[0],bound=bool(binds),early=early,passed=passed,
                         miss=next((i+1 for i,s in enumerate(slack) if s<0),None),
                         required=max(0.,-min(slack)),potential=not passed and ready<=500))
    return rows


def combine(rows):
    failed=[x for x in rows if not x["passed"]]
    possible=[x for x in failed if x["potential"]]
    return dict(n=len(rows),failed=len(failed),first=sum(x["miss"]==1 for x in failed),
                late=len(failed)-len(possible),possible=len(possible),
                bound=sum(x["bound"] for x in possible),early=sum(x["early"] for x in possible),
                early_total=sum(x["early"] for x in rows),
                by_depth=dict(sorted(Counter(x["depth"] for x in possible).items())),
                within80=sum(x["required"]<=80 for x in possible),
                bound80=sum(x["bound"] and x["required"]<=80 for x in possible))


def read(root):
    report=json.loads((root/"mapped_report.json").read_text())["new"]
    assert report["batches"]==[83,84]
    logs={n:json.loads((root/f"traffic{n}.json").read_text()) for n in report["batches"]}
    records={}
    summary={}
    for name in ARMS:
        cells=[]
        for x in report["samples"][name]:
            d=logs[x["batch"]]
            r,=[r for r in d["runs"] if (r["arm"],r["rep"])==(name,x["rep"])]
            rows=inspect(d,r,x)
            cells.append(dict(batch=x["batch"],rep=x["rep"],rows=rows,summary=combine(rows)))
        assert len(cells)==4
        records[name]=cells
        summary[name]=combine([x for c in cells for x in c["rows"]])
    effects={}
    for other in ("flat","preload","copy","slots"):
        changes=[]
        for a,b,p in zip(records["relay"],records[other],report["pairs"]["relay vs "+other]["runs"],strict=True):
            assert (a["batch"],a["rep"])==(b["batch"],b["rep"])==(p["batch"],p["rep"])
            for s,t in zip(a["rows"],b["rows"],strict=True):
                j=s["id"]
                assert t["id"]==j
                delta=int(s["passed"])-int(t["passed"])
                assert delta==int(j in p["gained"])-int(j in p["lost"])
                if delta:
                    changes.append(dict(batch=a["batch"],rep=a["rep"],id=j,delta=delta,early=s["early"],
                                        bound=s["bound"],other_bound=t["bound"],
                                        wait_delta=s["wait"]-t["wait"],order_changes=p["order"]))
        effects[other]=changes
    return dict(summary=summary,changes=effects,records=records)


if __name__=="__main__":
    out=read(Path(sys.argv[1]))
    if "--table" in sys.argv:
        print("| 策略 | 未达标 | 首项超时 | 初次分配已超时 | 分配及时仍失败 | 其中绑定 | 其中提前验证 | 整条提前 80 ms 可救 | 其中绑定 |")
        print("|---|"+"---:|"*8)
        for k,z in out["summary"].items():
            print("| "+k+" | "+" | ".join(str(z[key]) for key in
                  ("failed","first","late","possible","bound","early","within80","bound80"))+" |")
        print()
        print("| relay 对照 | 新达标 / 失去达标 | 其中提前验证 | 两侧都未绑定 |")
        print("|---|---:|---:|---:|")
        for arm,changes in out["changes"].items():
            def count(select):
                return " / ".join(str(sum(x["delta"]==v and select(x) for x in changes)) for v in (1,-1))
            print("| "+arm+" | "+count(lambda x:True)+" | "+count(lambda x:x["early"])+
                  " | "+count(lambda x:not x["bound"] and not x["other_bound"])+" |")
    else:
        print(json.dumps(out,indent=2))
