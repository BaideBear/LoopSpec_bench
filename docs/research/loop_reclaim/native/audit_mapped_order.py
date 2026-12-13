"""Order-only control. Keep the original comparisons in mapped_report unchanged."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from audit_mapped import run,ARMS


def intervals(row):
    return [(t,end) for t,ops,_,_,_,rows,end in row["events"] if rows]


def timing(r,gc):
    waves=intervals(r)
    center=median(end-now for now,end in waves)
    durations=[end-now for now,end in waves]
    i=max(range(len(waves)),key=durations.__getitem__)
    start=r.get("start",0)
    events=[]
    for gen,left,right in gc:
        a,b=left-start,right-start
        if b<=0 or a>=r["ms"]:
            continue
        assert 0<=a<=b<=r["ms"]+1
        overlap=[(j,min(b,end)-max(a,now)) for j,(now,end) in enumerate(waves)
                 if min(b,end)>max(a,now)]
        events.append(dict(gen=gen,at=a,ms=b-a,overlap=overlap))
    flagged=[j for j,t in enumerate(durations) if t>2*center]
    return dict(arm=r["arm"],rep=r["rep"],ms=r["ms"],n=len(waves),median=center,
                high=durations[i],index=i,slow=flagged,gc=events)


def audit(root,stem):
    old=json.loads((root/"traffic83.json").read_text())
    d=json.loads((root/f"{stem}.json").read_text())
    assert old["status"]==d["status"]=="ok" and tuple(old["arms"])==ARMS
    order=list(ARMS)
    order[2],order[6]=order[6],order[2]
    assert order==d["arms"] and d["repeats"]==2
    assert [r["arm"] for r in d["runs"]]==order+order[::-1]
    assert [r["rep"] for r in d["runs"]]==[0]*8+[1]*8
    for key in ("cfg","origins","ids","inputs","initial","pre_drop","arrivals","work","base",
                "reference","candidates","stops","committed_only","model","cohort","device","torch","triton"):
        assert old[key]==d[key],key
    for key,value in old["allocation"].items():
        if key not in ("live","reserved"):
            assert value==d["allocation"][key]
    assert set(d["sources"])=={*old["sources"],"mapped_order.py"}
    for name,h in d["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==h
        if name!="mapped_order.py":
            assert old["sources"][name]==h
    assert d["gc"]["enabled"]
    stop=0.
    for gen,left,right in d["gc"]["events"]:
        assert gen in (0,1,2) and stop<=left<=right
        stop=right
    stop=0.
    for r in d["runs"]:
        assert stop<=r["start"]
        stop=r["start"]+r["ms"]
    samples=[run(d,r) for r in d["runs"]]
    before=[timing(r,[]) for r in old["runs"]]
    after=[timing(r,d["gc"]["events"]) for r in d["runs"]]
    summary={}
    for k in ARMS:
        p=[x for x in samples if x["arm"]==k]
        passed=sum(len(x["passed"]) for x in p)
        summary[k]=dict(passed=passed,rate=1000*passed/sum(x["ms"] for x in p))
    return dict(before=before,after=after,summary=summary,
                runs=len(samples),outputs=len(samples)*sum(d["work"]),samples=samples)


def show(d):
    print("| 顺位 | 原策略 | 最长步 ms | 换序策略 | 最长步 ms | 同一步内 GC ms | 第 2 代回收次数 |")
    print("|---:|---|---:|---|---:|---:|---:|")
    for i,(old,new) in enumerate(zip(d["before"],d["after"],strict=True),1):
        gc=sum(t for x in new["gc"] for j,t in x["overlap"] if j==new["index"])
        n=sum(x["gen"]==2 for x in new["gc"])
        print(f'| {i} | {old["arm"]} | {old["high"]:.2f} | {new["arm"]} | {new["high"]:.2f} | {gc:.2f} | {n} |')
    print()
    print("| 策略 | 全程达标 / 96 | 每秒达标 |")
    print("|---|---:|---:|")
    for k,x in d["summary"].items():
        print(f'| {k} | {x["passed"]} | {x["rate"]:.3f} |')


if __name__=="__main__":
    d=audit(Path(sys.argv[1]),sys.argv[2])
    if "--table" in sys.argv:
        show(d)
    else:
        print(json.dumps(d,indent=2))
