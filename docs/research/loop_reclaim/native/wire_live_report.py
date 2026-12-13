"""Paired comparisons. Group by queue, with repeats as paired measurements."""
import json
from pathlib import Path
from statistics import mean
import sys

from eot_inputs import digest
from eot_report import aggregate,compare
from wire_policy import ARMS

PAIRS=(("delta","kv"),("delta","exp"),("delta","x"),("delta","xe"),("delta","xd"),
       ("xd","x"),("xd","xe"),("xd","kv"),("half","delta"),("half","xd"),
       *(( "path",r) for r in ("permuted","back","one","half","three","delta","xd","exp","xe","x","kv")))


def groups(rows):
    def summary(rs):
        v=aggregate(rs)
        v.update(**{k:sum(r[k] for r in rs) for k in ("cold_hits","warm_hits","expired","copies")},
                 **{k:mean(r[k] for r in rs) for k in ("step_ms","root_ms","dma_ms","queue_mean_ms")},
                 peak=max(r["peak"] for r in rs))
        return v
    g={a:[r for r in rows if r["arm"]==a] for a in ARMS}
    assert len(set(map(len,g.values())))==1
    return dict(summary={k:summary(rs) for k,rs in g.items()},
                pairs={a+" vs "+b:compare(g[a],g[b]) for a,b in PAIRS})


def collect(root,last):
    raw=[]
    files=[]
    for n in range(101,last+1):
        data=[]
        for o in (0,1):
            name=f"wire{n}_{o}"
            d=json.loads((root/f"{name}.json").read_text())
            a=json.loads((root/f"{name}_audit.json").read_text())
            assert a["sha256"]==digest(root/f"{name}.json") and (n,o)==(a["n"],a["order"])
            assert all((n,o)==(x["batch"],x["rep"]) for x in a["samples"])
            data.append(d)
            raw.extend(a.pop("samples"))
            files.append(a)
        left,right=data
        for k in ("n","model","cohort","torch","triton","device","sources","ids","inputs","anchors",
                  "reference","initial","marked","warm_preds","candidates","arrivals","events","staging"):
            assert left[k]==right[k],k
        assert left["cfg"]["arms"]==right["cfg"]["arms"][::-1]
        for a,b in zip(left["checkpoint"],right["checkpoint"],strict=True):
            assert a["banks"]==b["banks"]
        for a,b in zip(left["runs"],right["runs"][::-1],strict=True):
            assert a["policy"]==b["policy"] and a["rate"]==b["rate"] and a["formats"]==b["formats"]
    grouped={}
    for rate in (0,20):
        xs=[r for r in raw if r["cap"]==rate]
        grouped[rate]=groups(xs)
        grouped[rate]["queues"]={n:groups([x for x in xs if x["batch"]==n])["summary"]
                                 for n in range(101,last+1)}
    return dict(last=last,runs=len(raw),outputs=sum(x["outputs"] for x in files),files=files,
                copies=sum(x["copies"] for x in files),groups=grouped,
                details=[{k:r[k] for k in ("batch","rep","arm","cap","passed","ms","graphs",
                        "step_ms","root_ms","first95","resident","p95","uploads")} for r in raw])


def table(result):
    print("# 在线恢复与投机确认的同卡实测\n")
    print(f'第 101 至 {result["last"]} 批，{result["runs"]} 轮，{result["outputs"]:,} 个确认输出，'
          f'{result["copies"]:,} 笔传输。原有用户和新到用户共同计入全程达标。')
    print("P95 先在每轮新到请求中计算再平均。上传按每轮十进制 GB。时间为 ms。\n")
    for rate,s in result["groups"].items():
        print("## "+("20 GB/s 主机发起限额" if rate else "不限速")+"\n")
        print("| 方法 | 达标 | 每秒达标 | token/s | 新到首项 P95 | 新到完成 P95 | 原有完成 | 根就绪 | 图步 | 上传 GB |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k,v in s["summary"].items():
            print(f'| {k} | {v["hits"]}/{v["count"]} | {v["rate"]:.3f} | {v["tps"]:.2f} | '
                  f'{v["first95"]:.1f} | {v["p95"]:.1f} | {v["resident"]:.1f} | '
                  f'{v["root_ms"]:.1f} | {v["step_ms"]:.2f} | {v["uploads"]/1e9:.3f} |')
        print("\n| 候选对对照 | 逐次每秒达标变化 % | 合计 | 增 / 减 | token/s | 首项 P95 | 完成 P95 | 原有完成 | 上传 |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for k,p in s["pairs"].items():
            rates=" / ".join(f'{r["rate"]:+.1f}' for r in p["runs"])
            fields=("tps","first95","p95","resident","uploads")
            cells=" | ".join(f"{p[k]:+.2f}%" for k in fields)
            print(f'| {k} | {rates} | {p["rate"]:+.2f}% | {p["gain"]} / {p["loss"]} | {cells} |')
        if rate==0:
            print()


if __name__=="__main__":
    result=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(result)
    else:
        print(json.dumps(result,indent=2))
