"""Account for *nine* potential root slots per executed graph, independently of row packing."""
from collections import Counter
from pathlib import Path
import json
import sys


KINDS=("empty","early","late","start","gap","commit")


def analyze(d,r):
    n=len(d["reference"])
    busy=Counter()
    weighted=Counter()
    users=[Counter() for _ in range(n)]
    live={j:set(range(4)) for j in range(8)}
    projected=[(j,b) for j,b,*_ in r["transfers"] if b>=0]
    phases={k:Counter() for k in ("saturated","between","drain")}
    waiting=set(range(8,n))
    q=0
    first={}
    emitted=Counter()
    gap=0
    expected=sum(3-p[0] for p in d["initial"])
    roots={}
    depths=Counter()
    after=Counter()
    def add(kind,dt,j=None):
        busy[kind]+=1
        weighted[kind]+=dt/9
        if j is not None:
            users[j][kind]+=1
    for now,incoming,done,moves,rows,end,marked in r["events"]:
        for j in incoming:
            waiting.remove(j)
            live[j]=set()
        pressure=any(d["arrivals"][j]<=now for j in waiting)
        phase=phases["saturated" if pressure else "between" if waiting else "drain"]
        assert not pressure or len(rows)==9
        while q<done:
            j,b=projected[q]
            live[j].add(b)
            q+=1
        if not any(k for j,i,p,k in rows):
            continue
        dt=end-now
        phase["ms"]+=dt
        phase["graphs"]+=1
        phase["empty"]+=9-len(rows)
        phase["issued"]+=sum(int(bool(k)) for j,i,p,k in rows)
        phase["commits"]+=sum(int(bool(k) and p[0]==3) for j,i,p,k in rows)
        phase["rows"]+=sum(k for j,i,p,k in rows)
        for _ in range(9-len(rows)):
            add("empty",dt)
        for j,i,p,k in rows:
            if j in roots:
                # Each confirmed root yields a new root, except at EOS or
                # the limit. Every missing band of that next root requires
                # one future non-committing root step.
                before,width=roots.pop(j)
                if len(before)==1:
                    assert p[0]==0
                    kind="absent"
                elif p[0]==before[1]+int(width>=2):
                    kind="held" if width<2 else "advanced"
                else:
                    assert p[0]==0
                    kind="reset"
                gap+=3-p[0]
                after[kind]+=3-p[0]
                depths[p[0]]+=1
            if not k:
                # The 32-row rule always gives a row to a ready root.
                assert p[0] not in live[j]
                add("early" if j not in first else "late",dt,j)
                continue
            assert p[0] in live[j]
            first.setdefault(j,now)
            if p[0]<3:
                add("gap" if emitted[j] else "start",dt,j)
            else:
                add("commit",dt,j)
                emitted[j]+=1
                if emitted[j]<len(d["reference"][j]):
                    roots[j]=p,k
    assert not roots and len(first)==n
    assert busy["commit"]==sum(map(len,d["reference"]))
    assert busy["gap"]==gap==sum(after.values()) and busy["start"]==expected
    assert sum(depths.values())==busy["commit"]-n
    for j,user in enumerate(users):
        assert user["start"]==3-d["initial"][j][0] and user["commit"]==len(d["reference"][j])
    assert sum(busy.values())==9*len(r["preds"])
    assert sum(v["graphs"] for v in phases.values())==len(r["preds"])
    assert sum(v["empty"] for v in phases.values())==busy["empty"]
    assert sum(v["issued"] for v in phases.values())==busy["commit"]+busy["start"]+busy["gap"]
    assert sum(v["commits"] for v in phases.values())==busy["commit"]
    assert sum(v["rows"] for v in phases.values())==r["rows"]["head"]
    other=r["ms"]-sum(weighted.values())
    assert other>=-1.e-6
    return dict(arm=r["schedule"],batch=d["n"],order=d["cfg"]["order"],root_steps=dict(busy),phases=phases,
                time=dict(weighted)|dict(other=other),ms=r["ms"],gap_kinds=dict(after),
                next_depth=dict(depths),users=list(map(dict,users)))


def collect(root,last):
    rows=[]
    for n in range(97,last+1):
        for o in (0,1):
            d=json.loads((root/f"pulse{n}_{o}.json").read_text())
            rows.extend(analyze(d,r) for r in d["runs"])
    result={}
    for label,ns in [("dev",[97]),("repeat",[98,99])]:
        if max(ns)>last:
            continue
        result[label]={}
        for arm in sorted({r["arm"] for r in rows}):
            xs=[r for r in rows if r["batch"] in ns and r["arm"]==arm]
            assert len(xs)==2*len(ns)
            counts=sum([Counter(r["root_steps"]) for r in xs],Counter())
            times=sum([Counter(r["time"]) for r in xs],Counter())
            assert abs(sum(times.values())-sum(r["ms"] for r in xs))<1.e-5
            ps={k:dict(sum((x["phases"][k] for x in xs),Counter())) for k in xs[0]["phases"]}
            result[label][arm]=dict(phases=ps,runs=len(xs),counts={k:counts[k] for k in KINDS},
                ms={k:times[k]/len(xs) for k in (*KINDS,"other")})
    return dict(summary=result,runs=rows)


def table(d):
    print("# 每个解码步的九个请求位置用在了哪里\n")
    print("每个执行解码的图步按九个请求位置记账，和实际使用了多少行不同。一个位置的时间份额是该步耗时的九分之一。"
          "时间份额用于复算，不代表移除某类工作就能省下相同时间。")
    for tag,rows in d["summary"].items():
        print("\n## "+("97" if tag=="dev" else "98 和 99"))
        print("\n| 策略 | 排队期图数 | 排队期平均行 | 排队期 ms/轮 | 到达间隙空位 | 排空期图数 | 排空期空位 | 排空期 ms/轮 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name,r in rows.items():
            s,b,e=(r["phases"][k] for k in ("saturated","between","drain"))
            print(f'| {name} | {s["graphs"]} | {s["rows"]/s["graphs"]:.1f} | {s["ms"]/r["runs"]:.1f} | '
                  f'{b.get("empty",0)} | {e["graphs"]} | {e["empty"]} | {e["ms"]/r["runs"]:.1f} |')
        for key in ("counts","ms"):
            title="位置总数" if key=="counts" else "平均每轮 ms"
            keys=KINDS if key=="counts" else (*KINDS,"other")
            print("\n| "+title+" | 空位 | 首次获行前 | 获行后缺根 | 首次确认前推进 | 后续补深度 | 确认 |"+
                  (" 其他 |" if key=="ms" else ""))
            print("|---|"+"---:|"*len(keys))
            for name,r in rows.items():
                nums=[str(r[key][k]) if key=="counts" else f'{r[key][k]:.2f}' for k in keys]
                print("| "+name+" | "+" | ".join(nums)+" |")


if __name__=="__main__":
    data=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,separators=(",",":")))
