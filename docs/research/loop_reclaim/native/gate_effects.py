"""Where does a matched request change its deadline slack? Fixed deadline increments."""
from pathlib import Path
import json
from statistics import mean
import sys
from eot_inputs import digest


def profile(d,r,x):
    admitted={j:now for now,entered,*_ in r["events"] for j in entered}
    started={j:t for (j,b,*_),(_,t,_,_) in zip(r["transfers"],r["issues"],strict=True)
             if b==d["initial"][j][0]}
    ran={}
    for now,enter,done,moves,rows,end,marked in r["events"]:
        for j,lane,p,k in rows:
            if k and j>=8:
                ran.setdefault(j,now)
    vals=[]
    for j in range(24):
        a=d["arrivals"][j]
        tau=[t-a-100*i for i,t in enumerate(r["times"][j])]
        b=max(tau)
        hit=b<=500
        assert hit==(j in x["passed"])
        # An exact integral over first deadlines in [300,800] ms, holding
        # the following 100 ms increments and the observed run fixed.
        f=min(1.,max(0.,(800-b)/500))
        if j<8:
            vals.append(dict(user=j,hit=hit,critical=b,fraction=f))
            continue
        parts=[admitted[j]-a,started[j]-admitted[j],ran[j]-started[j],b-(ran[j]-a)]
        assert min(parts)>=0 and abs(sum(parts)-b)<1e-6
        vals.append(dict(user=j,path=d["initial"][j],hit=hit,critical=b,fraction=f,
                         tight=tau.index(b),parts=parts,first=r["times"][j][0]-a))
    return vals


def read(root,n,o):
    tag=f"gate{n}_{o}"
    f=root/(tag+".json")
    d=json.loads(f.read_text())
    audit=json.loads((root/(tag+"_audit.json")).read_text())
    assert d["status"]=="ok" and digest(f)==audit["sha256"]
    out={}
    for r,a in zip(d["runs"],audit["samples"],strict=True):
        if r["rate"]==20 and r["policy"] in ("kv","exp","delta"):
            arm=a["arm"]
            assert arm==r["policy"]+"."+r["gate"]
            out[arm]=dict(ms=r["ms"],users=profile(d,r,a))
    return out


def compare(rows,a,b):
    def rate(k):
        return 1000*sum(u["fraction"] for v in rows.values() for u in v[k]["users"])/sum(
                v[k]["ms"] for v in rows.values())
    pairs=[]
    for tag,v in rows.items():
        for x,y in zip(v[a]["users"],v[b]["users"],strict=True):
            assert x["user"]==y["user"]
            if x["user"]<8:
                continue
            assert x["path"]==y["path"]
            delta=[s-t for s,t in zip(x["parts"],y["parts"],strict=True)]
            pairs.append(dict(tag=tag,user=x["user"],path=x["path"],hit=int(x["hit"])-int(y["hit"]),
                         change=delta,before=y["critical"],after=x["critical"]))
    win=[p for p in pairs if p["hit"]>0]
    loss=[p for p in pairs if p["hit"]<0]
    def parts(seq):
        return [mean(p["change"][i] for p in seq) for i in range(4)] if seq else None
    return dict(name=f"{a} vs {b}",gain=win,loss=loss,mean=parts(pairs),winners=parts(win),
                losers=parts(loss),saved_zero=sum(p["path"]==[0] for p in win),
                before=rate(b),after=rate(a),integral_gain=100*(rate(a)/rate(b)-1))


def analyze(root,last):
    rows={f"{n}_{o}":read(root,n,o) for n in range(103,last+1) for o in (0,1)}
    pairs=[(m+"."+a,m+"."+b) for m in ("kv","exp","delta") for a,b in (
        ("root","full"),("prefix","root"),("prefix","full"))]
    pairs.extend(("delta."+g,"exp."+g) for g in ("full","root","prefix"))
    return dict(last=last,details=rows,comparisons=[compare(rows,a,b) for a,b in pairs])


def table(out):
    print("# 配对请求的时间分解与期限敏感性\n")
    print("20 GB/s。将同一请求所有交付耗时依次扣除 0、100、200… ms，最大值即该请求达标所需的最小首项预算。")
    print("下表为新用户的平均预算变化，单位 ms。四段相加即总变化，负值表示所需预算降低。")
    print("末列按首项预算 300–800 ms 均匀积分，比较全部用户的平均每秒达标。此为事后敏感性分析。\n")
    print("| 对照 | 新增 / 减少 | 新增中 R0 | 入场前 | 入场至根段发起 | 发起至首次执行 | 剩余预算 | 总变化 | 积分变化 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in out["comparisons"]:
        text=" | ".join(f"{v:+.1f}" for v in c["mean"])
        print(f'| {c["name"]} | {len(c["gain"])} / {len(c["loss"])} | {c["saved_zero"]} | {text} | '
              f'{sum(c["mean"]):+.1f} | {c["integral_gain"]:+.2f}% |')
    print("\n## 差分 KV 的 root 对 full，列出每个改变达标状态的回流用户\n")
    print("| 队列 | 用户 | 暂停轮次 | 原需预算 | 新需预算 | 入场前 | 至根段发起 | 至首次执行 | 剩余预算 |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    c=next(c for c in out["comparisons"] if c["name"]=="delta.root vs delta.full")
    for x in c["gain"]+c["loss"]:
        path=" / ".join(str(8*i) for i in x["path"])
        text=" | ".join(f"{v:+.1f}" for v in x["change"])
        print(f'| {x["tag"]} | {x["user"]} | {path} | {x["before"]:.1f} | {x["after"]:.1f} | {text} |')
    print("\n首次执行取调度器选择这一行的图步起点。剩余预算从该时刻起，含纠错和后续排队，已扣除各项的追加预算。")
    print("重跑会改变准入、交错和图步，分解只描述时间差在哪里出现，不能逐项解释为单独干预的因果收益。")


if __name__=="__main__":
    out=analyze(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(out)
    else:
        print(json.dumps(out,separators=(",",":")))
