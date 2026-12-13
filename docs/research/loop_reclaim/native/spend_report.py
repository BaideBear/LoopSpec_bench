"""All measurements, repeated inputs paired within each seed and order."""
import json
from pathlib import Path
from statistics import mean
import sys
from spend_policy import ARMS

PAIRS=tuple(("spend",r) for r in ("phase9","strict","pool","rank9","short9","lru20","old20","plain20"))+(
       ("phase9","rank9"),("phase9","short9"),("strict","phase9"),("pool","rank9"),("old20","pool"))


def group(root,ns):
    rows={k:[] for k in ARMS}
    for n in ns:
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert a["outputs"]==18*sum(d["work"]) and len(a["samples"])==18
        for i,x in enumerate(a["samples"],1):
            x.update(batch=n,order_index=i,tokens=sum(d["work"]))
            rows[x["arm"]].append(x)
    result={}
    for k,g in rows.items():
        ms=sum(x["ms"] for x in g)
        hits=sum(len(x["passed"]) for x in g)
        result[k]=dict(hits=hits,rate=1000*hits/ms,tps=1000*sum(x["tokens"] for x in g)/ms,
             worst_wait=max(x["worst_wait"] for x in g),maximum=max(x["maximum"] for x in g),
             slow=sum(x["long"] for x in g),
             **{key:mean(x[key] for x in g) for key in ("first","p95","resident","uploads","ms",
                  "gc_ms","first_step","wait_for_gpu","first95","original95","second")},
             **{key:sum(x[key] for x in g) for key in ("loans","tail","reloads","after_correction",
                  "fast","emitted10","late_start","ten","graphs","rejected","lost",
                  "live","live_reload","tail_reload","next_read","same","first_paid","mid","admit_late",
                  "aged","missed","wrong_pos","wrong_neg")},
             **{key:sum(len(x[key]) for x in g) for key in ("entered10","started10","verified10")})
    pairs={}
    for l,r in PAIRS:
        diffs=[]
        for a,b in zip(rows[l],rows[r],strict=True):
            assert (a["batch"],a["rep"])==(b["batch"],b["rep"])
            diffs.append(dict(batch=a["batch"],rep=a["rep"],
                gain=sorted(set(a["passed"])-set(b["passed"])),
                loss=sorted(set(b["passed"])-set(a["passed"])),
                delay=[s[-1]-t[-1] for s,t in zip(a["times"],b["times"],strict=True)],
                rate=100*(len(a["passed"])*b["ms"]/(len(b["passed"])*a["ms"])-1),
                long=a["long"] or b["long"]))
        times=[t for x in diffs for t in x["delay"]]
        pairs[l+" vs "+r]=dict(runs=diffs,gain=sum(len(x["gain"]) for x in diffs),
                loss=sum(len(x["loss"]) for x in diffs),slower=sum(t>250 for t in times),
                faster=sum(t< -250 for t in times),worst=max(times),
                **{key:100*(result[l][key]/result[r][key]-1) for key in
                ("rate","tps","first","first95","first_step","p95","resident","uploads")})
    return dict(batches=ns,summary=result,pairs=pairs,
        rounds=sorted([{k:x[k] for k in ("batch","order_index","arm","ms","high","gc_ms","long",
                 "reloads","p95","resident")}|dict(hits=len(x["passed"])) for g in rows.values() for x in g],
                 key=lambda t:(t["batch"],t["order_index"])))


def report(root,last):
    assert 91<=last<=93
    plan=json.loads((root/"spend_inputs.json").read_text())
    prev=json.loads((root/"lease_report.json").read_text())
    runs,outputs=prev["runs"],prev["outputs"]
    known=set()
    for i in range(1,last+1):
        d=json.loads((root/f"traffic{i:02}.json").read_text())
        if i>=91:
            for k in ("inputs","origins","ids"):
                assert d[k]==plan[str(i)][k]
            if i==91:
                sources=d["sources"]
                assert set(d["inputs"])<=known
            else:
                assert known.isdisjoint(d["inputs"]) and d["sources"]==sources
            a=json.loads((root/f"traffic{i}_audit.json").read_text())
            runs+=a["runs"]
            outputs+=a["outputs"]
        known.update(d["inputs"])
    assert len(known)==1344+(last-91)*48
    result=dict(through=last,online=len(known),runs=runs,outputs=outputs,dev=group(root,[91]))
    if last>91:
        result["new"]=group(root,list(range(92,last+1)))
    return result


def table(data):
    for tag,title in (("dev","开发"),("new","新输入")):
        if tag not in data:
            continue
        d=data[tag]
        print(f'## {title}，每组 {len(d["batches"])*96} 次会话')
        print()
        print("| 方法 | 达标 | 每秒达标 | 每秒输出 | 新到首项均值 ms | 首项 P95 ms | 完成 P95 ms | 原有完成 ms | 上传 GB/轮 |")
        print("|---|"+"---:|"*8)
        for k,x in d["summary"].items():
            print(f'| {k} | {x["hits"]} | {x["rate"]:.3f} | {x["tps"]:.2f} | {x["first"]:.1f} | '
                  f'{x["first95"]:.1f} | {x["p95"]:.1f} | {x["resident"]:.1f} | {x["uploads"]/1e9:.2f} |')
        print()
        print("| 方法 | 借用 / 满足释放条件 | 重载 / 其间发生纠错 | 两步内重载 | 第十路入场 / 推进 / 确认过 | 第十路确认项 | 到达至首次推进 ms | 入场至首次推进 ms | 首次推进超过 500 ms |")
        print("|---|"+"---:|"*8)
        for k,x in d["summary"].items():
            print(f'| {k} | {x["loans"]} / {x["tail"]} | {x["reloads"]} / {x["after_correction"]} | {x["fast"]} | '
                  f'{x["entered10"]} / {x["started10"]} / {x["verified10"]} | {x["emitted10"]} | '
                  f'{x["first_step"]:.1f} | {x["wait_for_gpu"]:.1f} | {x["late_start"]} |')
        print()
        print("| 方案 | 活跃覆盖 | 活跃重载 / 尾部重载 | 每人最多 | 用于首项 | 下一步已读 | 同一用户 | 超时入场 | 老化 | 最久等待 ms | 前两项停顿步 |")
        print("|---|"+"---:|"*10)
        for k,x in d["summary"].items():
            print(f'| {k} | {x["live"]} | {x["live_reload"]} / {x["tail_reload"]} | '
                  f'{x["maximum"]} | {x["first_paid"]} | {x["next_read"]} | {x["same"]} | {x["admit_late"]} | '
                  f'{x["aged"]} | {x["worst_wait"]:.1f} | {x["mid"]} |')
        print()
        print("| 配对 | 每秒达标 | 各轮 | 每秒输出 | 首项 P95 | 完成 P95 | 原有完成 | 上传 | 达标增 / 减 | 提前 / 推迟超 250 ms | 最长推迟 ms |")
        print("|---|"+"---:|"*10)
        for k,x in d["pairs"].items():
            vals=" / ".join(f'{g["rate"]:+.1f}%'+("*" if g["long"] else "") for g in x["runs"])
            print(f'| {k} | {x["rate"]:+.2f}% | {vals} | {x["tps"]:+.2f}% | {x["first95"]:+.2f}% | '
                  f'{x["p95"]:+.2f}% | {x["resident"]:+.2f}% | {x["uploads"]:+.2f}% | '
                  f'{x["gain"]} / {x["loss"]} | {x["faster"]} / {x["slower"]} | {x["worst"]:.1f} |')
        print()
        print("| 批次 | 顺位 | 方法 | 达标 | 排空 ms | 最长步 ms | GC ms | 重载 |")
        print("|---:|---:|---|---:|---:|---:|---:|---:|")
        for x in d["rounds"]:
            print(f'| {x["batch"]} | {x["order_index"]} | {x["arm"]} | {x["hits"]} | {x["ms"]:.1f} | '
                  f'{x["high"]:.1f} | {x["gc_ms"]:.1f} | {x["reloads"]} |')
        if tag=="dev" and "new" in data:
            print()


if __name__=="__main__":
    data=report(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,indent=2))
