"""Paired tests for incremental early execution, including failed contrasts."""
import json
from pathlib import Path
from statistics import mean
import sys
from eot_inputs import digest
from eot_report import aggregate,compare
from gate_policy import GATES,MODES

ARMS=[m+"."+g for m in MODES for g in GATES]+["early.prefix","late.prefix"]
PAIRS=[(m+"."+g,m+"."+h) for m in MODES for g,h in (
    ("root","full"),("prefix","root"),("prefix","full"))]
PAIRS+=[("delta."+g,m+"."+g) for g in GATES for m in ("exp","kv")]
PAIRS+=[(a+".prefix",b+".prefix") for a,b in (
    ("late","early"),("late","exp"),("delta","late"),("delta","early"))]


def group(samples,last):
    g={k:[r for r in samples if r["arm"]==k] for k in ARMS}
    for rows in g.values():
        assert [(r["batch"],r["rep"]) for r in rows]==[(n,o) for n in range(103,last+1) for o in range(2)]
    summary={}
    pairs={}
    for k,rows in g.items():
        a=aggregate(rows)
        a.update(**{x:sum(r[x] for r in rows) for x in ("cold_hits","warm_hits","partial_rows",
              "partial_drafts","partial_first","early")},step_ms=mean(r["step_ms"] for r in rows))
        a["queues"]={n:aggregate([r for r in rows if r["batch"]==n]) for n in range(103,last+1)}
        summary[k]=a
    for x,y in PAIRS:
        meta=compare(g[x],g[y])
        seq=[r["rate"] for r in meta["runs"]]
        slopes={n:100*(summary[x]["queues"][n]["rate"]/summary[y]["queues"][n]["rate"]-1)
                for n in range(103,last+1)}
        if x.split(".")[0]==y.split(".")[0]:
            assert all(a["uploads"]==b["uploads"] for a,b in zip(g[x],g[y],strict=True))
        meta.update(queues=slopes,screen=last==104 and min(slopes.values())>0 and sum(v>0 for v in seq)>=3)
        pairs[x+" vs "+y]=meta
    interaction={}
    for base in ("kv","exp"):
        def diff(fn):
            return ((fn("delta.prefix")-fn("delta.full"))-
                    (fn(base+".prefix")-fn(base+".full")))
        interaction[base]=dict(net=diff(lambda k:summary[k]["rate"]),
                    individual=[diff(lambda k:1000*len(g[k][i]["passed"])/g[k][i]["ms"])
                                for i in range(len(g["kv.full"]))])
    return dict(arms=summary,pairs=pairs,interaction=interaction)


def collect(root,last):
    assert last in (103,104)
    rows=[]
    files=[]
    for n in range(103,last+1):
        raw=[]
        for order in (0,1):
            name=f"gate{n}_{order}"
            a=json.loads((root/(name+"_audit.json")).read_text())
            f=root/(name+".json")
            assert (a["sha256"],a["n"],a["order"])==(digest(f),n,order)
            raw.append(json.loads(f.read_text()))
            rows.extend(a.pop("samples"))
            files.append(a)
        x,y=raw
        assert x["cfg"]["arms"]==y["cfg"]["arms"][::-1]
        for k in ("device","sources","model","cohort","triton","torch","inputs","anchors","reference",
                  "warm_preds","initial","candidates","marked","ids","arrivals","events","staging"):
            assert x[k]==y[k],k
        for a,b in zip(x["checkpoint"],y["checkpoint"],strict=True):
            assert a["banks"]==b["banks"]
        for a,b in zip(x["runs"],y["runs"][::-1],strict=True):
            assert all(a[k]==b[k] for k in ("rate","policy","gate","formats","tokens"))
    rates={r:group([t for t in rows if t["cap"]==r],last) for r in (20,0)}
    return dict(last=last,files=files,runs=len(rows),outputs=sum(f["outputs"] for f in files),
                copies=sum(f["copies"] for f in files),rates=rates)


def table(d):
    print("# 部分恢复时执行投机位置的真实配对测量\n")
    print(f'共 {d["runs"]} 轮实际服务，{d["outputs"]:,} 个 R32 输出，{d["copies"]:,} 笔真实上传。')
    print("每秒全程达标按合计达标人数除以合计排空秒数。时间为 ms。每轮新到 P95 取平均。")
    print("未齐时的行数和其中后继行、首发用户都按新到请求计。每轮上传按十进制 GB。")
    for rate,r in d["rates"].items():
        print("\n## "+("20 GB/s 主机限额" if rate else "不限速")+"\n")
        print("| 表示与条件 | 达标 | 每秒达标 | token/s | 首项 P95 | 完成 P95 | 在场均值 | 上传 | 未齐行 | 其中后继 | 未齐首发 |")
        print("|---|"+"---:|"*10)
        for k,s in r["arms"].items():
            print(f'| {k} | {s["hits"]}/{s["count"]} | {s["rate"]:.3f} | {s["tps"]:.2f} | '
                  f'{s["first95"]:.1f} | {s["p95"]:.1f} | {s["resident"]:.1f} | {s["uploads"]/1e9:.3f} | '
                  f'{s["partial_rows"]} | {s["partial_drafts"]} | {s["partial_first"]} |')
        print("\n| 对照 | 分次变化 % | 各队列变化 % | 每秒达标 | 增 / 减 | token/s | 首项 P95 | 完成 P95 | 在场均值 | 方向筛选 |")
        print("|---|"+"---:|"*9)
        for k,p in r["pairs"].items():
            a=" / ".join(f'{u["rate"]:+.2f}' for u in p["runs"])
            b=" / ".join(f'{v:+.2f}' for v in p["queues"].values())
            direction=("通过" if p["screen"] else "未通过") if d["last"]==104 else "待第二批"
            print(f'| {k} | {a} | {b} | {p["rate"]:+.2f}% | {p["gain"]} / {p["loss"]} | '
                  f'{p["tps"]:+.2f}% | {p["first95"]:+.2f}% | {p["p95"]:+.2f}% | '
                  f'{p["resident"]:+.2f}% | {direction} |')
        print("\n从 full 放宽到 prefix 的每秒达标变化，差分 KV 相对以下格式的额外变化为")
        for base,v in r["interaction"].items():
            print(f'- {base} 为 {v["net"]:+.3f} 请求/秒，分次值为 '+
                  " / ".join(f"{x:+.3f}" for x in v["individual"]))
    print("\n方向筛选按两队列分别为正，且四次至少三次同向。通过筛选也需要检查绝对增量和其他人的延迟。")


if __name__=="__main__":
    result=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(result)
    else:
        print(json.dumps(result,indent=2))
