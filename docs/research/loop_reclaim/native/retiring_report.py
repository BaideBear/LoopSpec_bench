"""Same histories and admission limits. Show both repeats separately."""
from pathlib import Path
from statistics import mean
import json
import sys
from audit_retiring import ARMS


def analyze(root):
    d=json.loads((root/"traffic81.json").read_text())
    a=json.loads((root/"traffic81_audit.json").read_text())
    n=sum(d["work"])
    results={}
    samples={}
    for name in ARMS:
        xs=[x for x in a["samples"] if x["arm"]==name]
        samples[name]=xs
        assert [x["rep"] for x in xs]==[0,1]
        total=sum(x["ms"] for x in xs)/1000
        passed=sum(len(x["passed"]) for x in xs)
        trace=[z for x in xs for z in x["trace"]]
        results[name]=dict(passed=passed,rate=passed/total,tps=n*2/total,seconds=total,
                           attempts=len(trace),pairs=sum(z["left"]==2 for z in trace),
                           canceled=sum("cancel" in z for z in trace),loaded=sum("ready" in z for z in trace),
                           early=sum(x["early"] for x in xs),success=sum(
                               z["new"] in x["passed"] for x in xs for z in x["trace"] if "early" in z),
                           **{k:mean(x[k] for x in xs) for k in
                               ("first","third","p95","resident","host","device","ticks")})
    contrasts={}
    for left,right in (("execute","pair"),("pair","final"),("execute","reserve"),
                       ("execute","slots"),("reserve","slots"),("final","reserve")):
        rows=[]
        for x,y in zip(samples[left],samples[right],strict=True):
            passed=set(x["passed"])
            before=set(y["passed"])
            early={z["new"] for z in x["trace"] if "early" in z}
            def deltas(h):
                return [u[h]-v[h] for u,v in zip(x["times"],y["times"],strict=True)]
            rows.append(dict(gained=sorted(passed-before),lost=sorted(before-passed),
                             order_changes=sum(i!=j for i,j in zip(x["admitted"],y["admitted"],strict=True)),
                             early_gain=sorted((passed-before)&early),early_loss=sorted((before-passed)&early),
                             rate=100*(len(passed)*y["ms"]/(len(before)*x["ms"])-1),
                             first=deltas(0),third=deltas(2),finish=deltas(-1)))
        contrast={k:100*(results[left][k]/results[right][k]-1) for k in ("rate","tps","p95","host")}
        contrast.update({k:sum(len(x[k]) for x in rows) for k in ("gained","lost","early_gain","early_loss")})
        contrast.update(reps=rows,slower250=sum(t>250 for x in rows for t in x["finish"]),
                        worst=max(t for x in rows for t in x["finish"]))
        contrasts[left+" vs "+right]=contrast
    # Post-hoc paired diagnostics. These are not independent test cases.
    selected=[]
    for x,y in zip(samples["execute"],samples["pair"],strict=True):
        original={z["new"]:z for z in y["trace"]}
        for u in x["trace"]:
            if "early" not in u:
                continue
            j=u["new"]
            a,b=x["times"][j-8],y["times"][j-8]
            selected.append(dict(rep=x["rep"],job=j,same=original.get(j,{}).get("old")==u["old"],
                                 first=a[0]-b[0],second=a[1]-b[1],third=a[2]-b[2],
                                 finish=a[-1]-b[-1],lead=u["full"]-u["early"]))
    paired=[x for x in selected if x["same"]]
    averages={k:mean(x[k] for x in paired) for k in ("first","second","third","finish","lead")} if paired else {}
    return dict(summary=results,contrasts=contrasts,selected=selected,same_donor_mean_ms=averages)


def show(data):
    print("| 方法 | 全程达标 / 96 | 每秒达标 | 输出每秒 | 新到首项 ms | 第三项 ms | 完成 P95 ms | 原有完成 ms | 每轮上传 GB | 每轮设备交接 GB |")
    print("|---|"+"---:|"*9)
    for k,x in data["summary"].items():
        print(f'| {k} | {x["passed"]} | {x["rate"]:.3f} | {x["tps"]:.1f} | {x["first"]:.1f} | '
              f'{x["third"]:.1f} | {x["p95"]:.1f} | {x["resident"]:.1f} | {x["host"]/1e9:.2f} | '
              f'{x["device"]/1e9:.2f} |')
    print()
    print("| 方法 | 绑定 | 其中剩两项 | 撤销 | 早载入 | 提前确认 | 提前确认且全程达标 |")
    print("|---|"+"---:|"*6)
    for k,x in data["summary"].items():
        print("| "+k+" | "+" | ".join(str(x[h]) for h in ("attempts","pairs","canceled","loaded","early","success"))+" |")
    print()
    print("| 配对 | 每秒达标 | 正序 / 反序 | 输出每秒 | 完成 P95 | 达标增 / 减 | 其中提前确认者增 / 减 | 推迟超 250 ms | 最长推迟 ms |")
    print("|---|"+"---:|"*8)
    for k,x in data["contrasts"].items():
        rates=" / ".join(f'{r["rate"]:+.2f}%' for r in x["reps"])
        print(f'| {k} | {x["rate"]:+.2f}% | {rates} | {x["tps"]:+.2f}% | {x["p95"]:+.2f}% | '
              f'{x["gained"]} / {x["lost"]} | {x["early_gain"]} / {x["early_loss"]} | '
              f'{x["slower250"]} | {x["worst"]:.1f} |')


if __name__=="__main__":
    data=analyze(Path(sys.argv[1]))
    if "--table" in sys.argv:
        show(data)
    else:
        print(json.dumps(data,indent=2))
