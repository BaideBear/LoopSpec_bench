"""Summaries keep development measurements and held-out histories separate."""
from pathlib import Path
import json
from statistics import mean
import sys
from eot_policy import ARMS

PAIRS=(("seal","suppress"),("seal","last"),("seal","nine"),("seal","free"),
       ("seal","hard"),("nine","blind9"),("suppress","hard"),("last","suppress"))


def aggregate(rows):
    seconds=sum(x["ms"] for x in rows)/1000
    hits=sum(len(x["passed"]) for x in rows)
    return dict(hits=hits,count=sum(x["population"] for x in rows),rate=hits/seconds,
        tps=sum(x["tokens"] for x in rows)/seconds,
        slow=sum(x["long"] for x in rows),maximum=max(x["maximum"] for x in rows),
        flagged=sum(len(x["signaled"]) for x in rows),
        reversed=sum(sum(x["revoked"].values()) for x in rows),
        **{k:mean(x[k] for x in rows) for k in ("first95","first","p95","resident","uploads","ms")},
        **{k:sum(x[k] for x in rows) for k in ("soft","multi","never","soft_reloads","evictions",
             "reloads","ten","lost","rows","graphs")})


def compare(a,b):
    assert all((x["batch"],x["rep"],x["horizon_ms"])==(y["batch"],y["rep"],y["horizon_ms"])
               for x,y in zip(a,b,strict=True))
    z=[]
    for x,y in zip(a,b,strict=True):
        z.append(dict(batch=x["batch"],rep=x["rep"],
             gain=sorted(set(x["passed"])-set(y["passed"])),
             loss=sorted(set(y["passed"])-set(x["passed"])),
             delay=[s[-1]-t[-1] for s,t in zip(x["times"],y["times"],strict=True)],
             rate=100*(len(x["passed"])*y["ms"]/(len(y["passed"])*x["ms"])-1),
             long=x["long"] or y["long"]))
    shifts=[t for row in z for t in row["delay"]]
    l,r=aggregate(a),aggregate(b)
    gain=sum(len(x["gain"]) for x in z)
    loss=sum(len(x["loss"]) for x in z)
    assert gain-loss==l["hits"]-r["hits"]
    return dict(runs=z,gain=gain,loss=loss,
           faster=sum(t< -250 for t in shifts),slower=sum(t>250 for t in shifts),worst=max(shifts),
           **{k:100*(l[k]/r[k]-1) for k in ("rate","tps","first95","first","p95","resident","uploads")})


def group(root,ns):
    g={k:[] for k in ARMS}
    batches={}
    rounds=[]
    for n in ns:
        d=json.loads((root/f"eot{n}.json").read_text())
        a=json.loads((root/f"eot{n}_audit.json").read_text())
        assert a["outputs"]==a["runs"]*sum(a["lengths"]) and a["runs"]==2*len(ARMS)
        cfg=d["cfg"]
        def cohort(indices):
            return dict(n=len(indices),stops=sum(bool(a["stops"][j]) for j in indices),
                        early=sum(a["lengths"][j]<cfg["max_tokens"] for j in indices),
                        tokens=sum(a["lengths"][j] for j in indices))
        batches[n]=dict(total=cohort(range(cfg["n"])),outputs=a["outputs"],runs=a["runs"],
            tasks={name:cohort([j for j,s in enumerate(d["ids"]) if s.startswith(name+":")])
                   for name in ("gsm8k","math500","humaneval")})
        for pos,x in enumerate(a["samples"],1):
            x.update(batch=n,horizon_ms=cfg["horizon_ms"],tokens=sum(a["lengths"]),population=cfg["n"])
            g[x["arm"]].append(x)
            rounds.append({k:x[k] for k in ("batch","arm","rep","ms","high","long","never","soft",
                "multi","reloads","soft_reloads","first95","p95")}|dict(hits=len(x["passed"]),position=pos))
    return dict(batches=batches,rounds=rounds,summary={k:aggregate(v) for k,v in g.items()},
        by_batch={n:{k:aggregate([x for x in v if x["batch"]==n]) for k,v in g.items()} for n in ns},
        pairs={l+" vs "+r:compare(g[l],g[r]) for l,r in PAIRS})


def make(root,last):
    assert last in (94,95,96)
    data=dict(through=last,dev=group(root,[94]))
    if last>94:
        data["held"]=group(root,range(95,last+1))
    sets=[data[k]["batches"] for k in ("dev","held") if k in data]
    data["runs"]=sum(x["runs"] for g in sets for x in g.values())
    data["outputs"]=sum(x["outputs"] for g in sets for x in g.values())
    data["histories"]=sum(x["total"]["n"] for g in sets for x in g.values())
    return data


def show(d):
    for tag in ("dev","held"):
        if tag not in d:
            continue
        g=d[tag]
        print("## "+("开发" if tag=="dev" else "验证")+"\n")
        for n,x in g["batches"].items():
            v=x["total"]
            detail="，".join(f'{k} {s["early"]}/{s["n"]}' for k,s in x["tasks"].items())
            print(f'- 第 {n} 批共 {v["n"]} 份历史，出现停止标记 {v["stops"]}，上限前结束 {v["early"]}。'
                  f'分类提前结束 {detail}。生成 {v["tokens"]} 项，含停止标记。')
        print("\n| 方法 | 达标 | 每秒达标 | 每秒生成 | 首项 P95 ms | 完成 P95 ms | 原有完成 ms | 上传 GB/轮 |")
        print("|---|"+"---:|"*7)
        for k,x in g["summary"].items():
            print(f'| {k} | {x["hits"]}/{x["count"]} | {x["rate"]:.3f} | {x["tps"]:.2f} | '
                  f'{x["first95"]:.1f} | {x["p95"]:.1f} | {x["resident"]:.1f} | {x["uploads"]/1e9:.2f} |')
        print("\n| 批次 | 方法 | 达标 | 每秒达标 | 标记过 / 撤销次数 | 未装入 | 覆盖 | 预测覆盖 / 其中多位置 | 重载 / 其中预测 | 每人最多 |")
        print("|---:|---|"+"---:|"*8)
        for n,arms in g["by_batch"].items():
            for k,x in arms.items():
                print(f'| {n} | {k} | {x["hits"]} | {x["rate"]:.3f} | {x["flagged"]} / {x["reversed"]} | '
                      f'{x["never"]} | {x["evictions"]} | {x["soft"]} / {x["multi"]} | '
                      f'{x["reloads"]} / {x["soft_reloads"]} | {x["maximum"]} |')
        print("\n| 配对 | 每秒达标 | 各轮 | 每秒生成 | 首项 P95 | 完成 P95 | 原有完成 | 上传 | 达标增 / 减 | 提前 / 推迟超 250 ms |")
        print("|---|"+"---:|"*9)
        for k,x in g["pairs"].items():
            vals=" / ".join(f'{r["rate"]:+.1f}%'+("*" if r["long"] else "") for r in x["runs"])
            print(f'| {k} | {x["rate"]:+.2f}% | {vals} | {x["tps"]:+.2f}% | {x["first95"]:+.2f}% | '
                  f'{x["p95"]:+.2f}% | {x["resident"]:+.2f}% | {x["uploads"]:+.2f}% | '
                  f'{x["gain"]} / {x["loss"]} | {x["faster"]} / {x["slower"]} |')
        print("\n| 批次 | 顺序 | 方法 | 达标 | 排空 ms | 最长图步 ms | 未装入 | 预测覆盖 | 重载 |")
        print("|---:|---:|---|"+"---:|"*6)
        for x in g["rounds"]:
            print(f'| {x["batch"]} | {x["position"]} | {x["arm"]} | {x["hits"]} | {x["ms"]:.1f} | '
                  f'{x["high"]:.1f} | {x["never"]} | {x["soft"]} | {x["reloads"]} |')
        if tag=="dev" and "held" in d:
            print()


if __name__=="__main__":
    d=make(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(d)
    else:
        print(json.dumps(d,indent=2))
