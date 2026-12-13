"""Separate compact repeat of the four contenders. No changes to GC or policies."""
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
import json
import sys

ORDER=("rank9","pool","nine","guard")
SOURCE=Path(__file__)


def execute(target,seed):
    assert seed in (145,146)
    import torch
    from pool_bench import bench
    args=Namespace(output=target,seed=seed,arms=list(ORDER),repeats=2,
                   population=48,horizon_ms=4000,length=1024,initial=8,hot=2,cap=8,
                   pattern="fast",warm=12,tick_ms=40.,copy_ms=200/3,backed=True,stagger=True,committed=10)
    assert not target.exists()
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
    data=json.loads(target.read_text())
    data["sources"][SOURCE.name]=sha256(SOURCE.read_bytes()).hexdigest()
    target.write_text(json.dumps(data,separators=(",",":"))+"\n")


def audit(root,stem):
    from audit_pool import run
    assert stem in ("confirm01","confirm02")
    source="traffic86.json" if stem=="confirm01" else "traffic87.json"
    prev=json.loads((root/source).read_text())
    d=json.loads((root/f"{stem}.json").read_text())
    assert prev["status"]==d["status"]=="ok"
    for key in ("cfg","model","cohort","device","torch","triton","ids","inputs","origins",
                "arrivals","work","repeats","base","stops","committed_only","pre_drop","candidates",
                "initial","reference","events","transfers"):
        assert d[key]==prev[key],key
    for k,v in prev["allocation"].items():
        if k not in ("live","reserved"):
            assert v==d["allocation"][k]
    assert d["sources"]=={**prev["sources"],SOURCE.name:sha256(SOURCE.read_bytes()).hexdigest()}
    for f,h in d["sources"].items():
        assert sha256((SOURCE.parent/f).read_bytes()).hexdigest()==h
    assert tuple(d["arms"])==ORDER
    assert [(r["rep"],r["arm"]) for r in d["runs"]]==[(i,k) for i in (0,1) for k in ORDER[::1-2*i]]
    rows=[run(d,r) for r in d["runs"]]
    stats={}
    for name in ORDER:
        pair=[x for x in rows if x["arm"]==name]
        total=sum(len(x["passed"]) for x in pair)
        ms=sum(x["ms"] for x in pair)
        stats[name]=dict(hits=total,rate=1000*total/ms,tps=2000*sum(d["work"])/ms,
                         p95=sum(x["p95"] for x in pair)/2,upload=sum(x["uploads"] for x in pair)/2e9,
                         high=max(x["high"] for x in pair),gc=max(x["gc_ms"] for x in pair))
    return dict(runs=len(rows),outputs=len(rows)*sum(d["work"]),stats=stats,samples=rows)


def table(result):
    print("| 方法 | 达标 / 96 | 每秒达标 | 每秒输出 | 新到完成 P95 ms | 上传 GB/轮 | 最长步 ms | 最大单轮 GC ms |")
    print("|---|"+"---:|"*7)
    for name,x in result["stats"].items():
        print(f'| {name} | {x["hits"]} | {x["rate"]:.3f} | {x["tps"]:.2f} | {x["p95"]:.1f} | '
              f'{x["upload"]:.2f} | {x["high"]:.2f} | {x["gc"]:.2f} |')


if __name__=="__main__":
    if sys.argv[1]=="run":
        execute(Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 145)
    else:
        result=audit(Path(sys.argv[1]),sys.argv[2])
        if "--table" in sys.argv:
            table(result)
        else:
            print(json.dumps(result,indent=2))
