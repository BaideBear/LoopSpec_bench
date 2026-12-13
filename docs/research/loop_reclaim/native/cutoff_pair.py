"""Paired comparison of live transfer decisions. No simulation in primary metrics."""
import json
from pathlib import Path
from statistics import mean
import sys

from cutoff_inputs import ARMS,config
from eot_inputs import digest

BASES=("fifo","arrival","flat_pack","root_pack")
PAIRS=[("depth_pack",p) for p in (*BASES,"depth")]
PAIRS.extend((p,"fifo") for p in ("arrival","flat_pack","root_pack","depth"))


def aggregate(seq):
    seconds=sum(x["ms"] for x in seq)/1000
    hits=sum(len(x["passed"]) for x in seq)
    return dict(rate=hits/seconds,tps=sum(x["tokens"] for x in seq)/seconds,
        hits=hits,count=24*len(seq),new=sum(j>=8 for x in seq for j in x["passed"]),
        integrated=sum(x["integrated"] for x in seq)/seconds,
        **{k:mean(x[k] for x in seq) for k in ("ms","uploads","first95","p95","resident","step_ms",
            "root_ms","decision_mean_ms","decision_total_ms","queue_mean_ms","overtakes")},
        **{k:max(x[k] for x in seq) for k in ("decision_max_ms","max_wait_ms","max_restore_ms","queue_max_ms")})


def pair(g,h,last):
    def gain(x,y):
        return 100*(x/y-1)
    a,b=aggregate(g),aggregate(h)
    cells=[]
    for x,y in zip(g,h,strict=True):
        for key in ("batch","rep","policy","cap","uploads","tokens"):
            assert x[key]==y[key]
        assert x["payload"]==y["payload"]
        assert x["internal"]==y["internal"]
        winners=sorted(set(x["passed"])-set(y["passed"]))
        losers=sorted(set(y["passed"])-set(x["passed"]))
        delay=[tx[-1]-ty[-1] for tx,ty in zip(x["times"],y["times"],strict=True)]
        cells.append(dict(n=x["batch"],rep=x["rep"],won=winners,lost=losers,delay=delay,
            rate=gain(aggregate([x])["rate"],aggregate([y])["rate"]),
            shifted=sum(s!=t for s,t in zip(x["issued"],y["issued"],strict=True))))
    queues={}
    for n in range(105,last+1):
        f=lambda seq:aggregate([x for x in seq if x["batch"]==n])["rate"]
        queues[n]=gain(f(g),f(h))
    wins=sum(len(c["won"]) for c in cells)
    losses=sum(len(c["lost"]) for c in cells)
    assert wins-losses==a["hits"]-b["hits"]
    shifts=[v for c in cells for v in c["delay"]]
    return dict(**{k:gain(a[k],b[k]) for k in ("rate","tps","first95","p95","resident","integrated")},
        cells=cells,queues=queues,wins=wins,losses=losses,slower250=sum(x>250 for x in shifts),
        faster250=sum(x< -250 for x in shifts),worst=max(shifts),best=min(shifts),
        direction=last==106 and min(queues.values())>0 and sum(c["rate"]>0 for c in cells)>=3)


def compare(rows,last,mode,cap):
    group={p:[r for r in rows if (r["policy"],r["cap"],r["dispatch"])==(mode,cap,p)] for p in ARMS}
    for seq in group.values():
        assert [(x["batch"],x["rep"]) for x in seq]==[(i,o) for i in range(105,last+1) for o in (0,1)]
    summaries={p:aggregate(seq) for p,seq in group.items()}
    pairs={p+" vs "+q:pair(group[p],group[q],last) for p,q in PAIRS}
    return dict(policy=mode,cap=cap,arms=summaries,pairs=pairs,
        screen=all(pairs["depth_pack vs "+q]["direction"] for q in BASES))


def collect(root,last):
    assert last in (105,106)
    rows=[]
    sources=[]
    for n in range(105,last+1):
        runs=[]
        for o in (0,1):
            name=f"cutoff{n}_{o}"
            f=root/(name+".json")
            d=json.loads(f.read_text())
            runs.append(d)
            a=json.loads((root/(name+"_audit.json")).read_text())
            assert d["status"]=="ok" and d["cfg"]==config(n,o)
            assert (a["n"],a["order"],a["sha256"],a["file"])==(n,o,digest(f),f.name)
            for r,x in zip(d["runs"],a.pop("samples"),strict=True):
                assert (r["policy"],r["dispatch"],r["rate"])==(x["policy"],x["dispatch"],x["cap"])
                assert (x["batch"],x["rep"])==(n,o) and x["ms"]==r["ms"] and r["tokens"]==d["reference"]
                needed=[max(t-d["arrivals"][j]-100*i for i,t in enumerate(ts)) for j,ts in enumerate(r["times"])]
                assert [j for j,u in enumerate(needed) if u<=500]==x["passed"]
                tr=r["transfers"]
                x.update(integrated=sum(min(1.,max(0.,(800-t)/500)) for t in needed),
                    issued=[(j,b) for j,b,*_ in tr],
                    payload=sorted((j,b,s) for j,b,i,s,*_ in tr),
                    internal=[[b for u,b,*_ in tr if u==j] for j in range(8,24)])
                rows.append(x)
            sources.append(a)
        d,e=runs
        assert d["cfg"]["arms"]==e["cfg"]["arms"][::-1]
        for k in ("device","n","sources","model","torch","triton","cohort","inputs","anchors","ids","initial",
                  "arrivals","reference","candidates","marked","warm_preds","events","staging"):
            assert d[k]==e[k],k
        for s,t in zip(d["checkpoint"],e["checkpoint"],strict=True):
            assert s["banks"]==t["banks"]
        for s,t in zip(d["runs"],e["runs"][::-1],strict=True):
            assert all(s[k]==t[k] for k in ("policy","dispatch","rate","formats","tokens"))
    assert len(rows)==24*len(sources)
    return dict(last=last,sources=sources,runs=len(rows),outputs=sum(a["outputs"] for a in sources),
        copies=sum(a["copies"] for a in sources),
        results=[compare(rows,last,m,c) for m in ("delta","exp") for c in (20,16)])


def table(out):
    print("# 跨请求安排循环 KV 传输的实测结果\n")
    print(f'共 {out["runs"]} 轮，{out["outputs"]:,} 个 R32 输出，{out["copies"]:,} 笔实际传输。')
    print("每批 24 条历史各执行正反两次。速率按总达标人数或输出数除以总秒数。")
    print("首项和完成 P95 先在各轮回流用户中计算再平均。在场为在场用户平均完成。")
    print("入场、提交、恢复取最慢值。分别从到达至入场、单笔报价至实际发起、到达至四段全部恢复。")
    print("延迟单位为 ms，决策为每笔平均及最慢微秒数。调序为每轮偏离当时队首的笔数，上传为每轮 GB。")
    print("方向按两队列分别为正且四次至少三次为正。积分为事后扫描首项预算 300 至 800 ms 的平均每秒达标变化。")
    for result in out["results"]:
        print(f'\n## {result["policy"]}，{result["cap"]} GB/s\n')
        print("| 策略 | 达标 | 每秒达标 | token/s | 首项 P95 | 完成 P95 | 在场 | 入场 | 提交 | 恢复 | 调序 | 决策 μs | 上传 |")
        print("|---|"+"---:|"*12)
        for k,x in result["arms"].items():
            print(f'| {k} | {x["hits"]}/{x["count"]} | {x["rate"]:.3f} | {x["tps"]:.2f} | {x["first95"]:.1f} | '
                  f'{x["p95"]:.1f} | {x["resident"]:.1f} | {x["max_wait_ms"]:.1f} | {x["queue_max_ms"]:.1f} | '
                  f'{x["max_restore_ms"]:.1f} | {x["overtakes"]:.1f} | {1e3*x["decision_mean_ms"]:.1f} / '
                  f'{1e3*x["decision_max_ms"]:.1f} | {x["uploads"]/1e9:.3f} |')
        print("\n| 比较 | 逐次 % | 分队列 % | 每秒达标 | 增 / 减 | token/s | 首项 P95 | 完成 P95 | 在场 | 积分 | 最多延长 ms | 方向 |")
        print("|---|"+"---:|"*11)
        for k,v in result["pairs"].items():
            xs=" / ".join(f'{c["rate"]:+.2f}' for c in v["cells"])
            qs=" / ".join(f'{g:+.2f}' for g in v["queues"].values())
            screen=("通过" if v["direction"] else "未过") if out["last"]==106 else "待第二批"
            print(f'| {k} | {xs} | {qs} | {v["rate"]:+.2f}% | {v["wins"]} / {v["losses"]} | {v["tps"]:+.2f}% | '
                  f'{v["first95"]:+.2f}% | {v["p95"]:+.2f}% | {v["resident"]:+.2f}% | {v["integrated"]:+.2f}% | '
                  f'{max(0,v["worst"]):.1f} | {screen} |')
        if out["last"]==106:
            print("\ndepth_pack "+("通过" if result["screen"] else "未通过")+"四个预定基线的联合方向筛选。")


if __name__=="__main__":
    result=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(result)
    else:
        print(json.dumps(result,indent=2))
