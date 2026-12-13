"""Paired goodput on measured clocks. A repeated history stays in its batch."""
from pathlib import Path
from statistics import mean
import json
import sys

from cap_study import ARMS,HORIZONS

PAIRS=(("cap0","phase9"),("cap1","cap0"),("cap2","cap1"),("cap3","cap2"),
       ("cap3","cap1"),("cap3","cap0"),("cap2","phase9"),("cap3","phase9"))


def aggregate(rows):
    seconds=sum(x["ms"] for x in rows)/1000
    hits=sum(len(x["passed"]) for x in rows)
    return dict(hits=hits,count=48*len(rows),rate=hits/seconds,
        levels=[sum(g) for g in zip(*(x["levels"] for x in rows),strict=True)],
        tps=sum(x["tokens"] for x in rows)/seconds,
        slow=sum(x["long"] for x in rows),maximum=max(x["maximum"] for x in rows),
        worst_wait=max(x["worst_wait"] for x in rows),
        **{k:mean(x[k] for x in rows) for k in ("first95","first","p95","resident","uploads",
             "first_step","wait_for_gpu","original95","ms")},
        **{k:sum(x[k] for x in rows) for k in ("aged","mid","late_start","first_fail","later_fail",
             "live","tail","reloads","tail_reload","live_reload","loans","ten","lost","rows","graphs")})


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


def group(t,h):
    names=ARMS
    a={k:[x for x in t if x["arm"]==k and x["horizon_ms"]==h] for k in names}
    assert len({len(g) for g in a.values()})==1 and len(a["phase9"]) in (2,4)
    return dict(summary={k:aggregate(g) for k,g in a.items()},
        by_batch={n:{k:aggregate([u for u in g if u["batch"]==n]) for k,g in a.items()}
            for n in sorted(set(x["batch"] for x in t))},
        pairs={l+" vs "+r:compare(a[l],a[r]) for l,r in PAIRS if l in a and r in a})


def make(root,last):
    assert last in (92,93)
    prev=json.loads((root/"stretch_report.json").read_text())
    assert prev["last"]==93
    rows=[]
    runs=outputs=0
    for n in range(92,last+1):
        d=json.loads((root/f"caps{n}_audit.json").read_text())
        assert len(d["samples"])==d["runs"]==20
        runs+=d["runs"]
        outputs+=d["outputs"]
        for i,x in enumerate(d["samples"],1):
            assert x["first_fail"]+x["later_fail"]==40-sum(j>=8 for j in x["passed"])
            assert sum(x["levels"])==x["tail"] and not x["live"]
            x.update(batch=n,position=i,tokens=d["outputs"]//d["runs"])
            rows.append(x)
    return dict(last=last,new_runs=runs,new_outputs=outputs,online=prev["online"],
                runs=runs+prev["runs"],outputs=outputs+prev["outputs"],
                clocks={h:group(rows,h) for h in HORIZONS},
                rounds=[{k:r[k] for k in ("batch","position","rep","arm","horizon_ms","ms","high",
                        "gc_ms","long","reloads","late_start","first95","p95","resident")}
                        |dict(hits=len(r["passed"])) for r in rows])


def show(d):
    for h,c in d["clocks"].items():
        title="本次交错测量"
        print(f"## {h} ms，{title}\n")
        print("| 策略 | 达标 | 每秒达标 | 每秒输出 | 首项 P95 ms | 完成 P95 ms | 原有完成 ms | 上传 GB/轮 | 重载 | 最多/人 |")
        print("|---|"+"---:|"*9)
        for k,x in c["summary"].items():
            print(f'| {k} | {x["hits"]}/{x["count"]} | {x["rate"]:.3f} | {x["tps"]:.2f} | '
                  f'{x["first95"]:.1f} | {x["p95"]:.1f} | {x["resident"]:.1f} | '
                  f'{x["uploads"]/1e9:.2f} | {x["reloads"]} | {x["maximum"]} |')
        print("\n| 批次 | 策略 | 达标 | 每秒达标 | 初次执行前超时 | 首项 / 后续失约 | 中途停顿步 | 老化 | 剩 1 / 2 / 3 项时覆盖 | 重载 | 超长轮次 |")
        print("|---:|---|"+"---:|"*9)
        for n,g in c["by_batch"].items():
            for k,x in g.items():
                print(f'| {n} | {k} | {x["hits"]} | {x["rate"]:.3f} | {x["late_start"]} | '
                      f'{x["first_fail"]} / {x["later_fail"]} | {x["mid"]} | {x["aged"]} | '
                      f'{x["levels"][0]} / {x["levels"][1]} / {x["levels"][2]} | {x["reloads"]} | {x["slow"]} |')
        print("\n| 配对 | 每秒达标 | 各轮 | 输出速率 | 首项 P95 | 完成 P95 | 原有完成 | 上传 | 达标增 / 减 | 提前 / 推迟超 250 ms |")
        print("|---|"+"---:|"*9)
        for k,x in c["pairs"].items():
            values=" / ".join(f'{r["rate"]:+.1f}%'+("*" if r["long"] else "") for r in x["runs"])
            print(f'| {k} | {x["rate"]:+.2f}% | {values} | {x["tps"]:+.2f}% | {x["first95"]:+.2f}% | '
                  f'{x["p95"]:+.2f}% | {x["resident"]:+.2f}% | {x["uploads"]:+.2f}% | '
                  f'{x["gain"]} / {x["loss"]} | {x["faster"]} / {x["slower"]} |')
        print()
    print("## 交错计时原顺序\n")
    print("| 批次 | 顺位 | 到达窗 ms | 策略 | 达标 | 排空 ms | 最长图步 ms | GC ms | 重载 |")
    print("|---:|---:|---:|---|"+"---:|"*5)
    for r in d["rounds"]:
        print(f'| {r["batch"]} | {r["position"]} | {r["horizon_ms"]} | {r["arm"]} | '
              f'{r["hits"]} | {r["ms"]:.1f} | {r["high"]:.1f} | {r["gc_ms"]:.1f} | {r["reloads"]} |')


if __name__=="__main__":
    data=make(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(data)
    else:
        print(json.dumps(data,indent=2))
