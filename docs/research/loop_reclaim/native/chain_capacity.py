"""Frozen-window opportunity audit. No acceleration inferred from these counts."""
from collections import Counter
import json
from pathlib import Path
import sys

from audit_chain_runtime import ARMS


def run(steps,path,kind,lag):
    # Earliest completion for a *fixed grouping*. At every stage there
    # is one mandatory wave using all rows at that depth. Taking its
    # first feasible tick cannot hurt any later dependent wave.
    groups={"serial":[[0],[1],[2]],"first":[[0],[1,2]],"sweep":[[0,1,2]]}
    elapsed=0
    completed=0
    assert len(path)>=3 and path[0]>path[1]>path[2]
    for group in groups[kind]:
        for d in range(path[group[-1]],4):
            elapsed+=lag
            width=sum(path[j]<=d for j in group)
            while elapsed<len(steps) and steps[elapsed]<width:
                elapsed+=1
            if elapsed>=len(steps):
                return completed
            elapsed+=1
        completed+=len(group)
    return completed


def inspect(d,r,v):
    # A later displacement ends this window even if the original
    # request cannot yet be assigned a full slot.
    active=None
    intervals={}
    for now,ops,_,_,_,rows,end in r["events"]:
        for i,j,op in ops:
            if op=="select":
                if active is not None:
                    intervals[active]["end"]=now
                active=j
                intervals[j]=dict(at=now,steps=[],usage=[])
            if op=="promote":
                assert active==j
                intervals[active]["end"]=now
                active=None
        if not rows or active is None:
            continue
        s=intervals[active]
        s["steps"].append(32-sum(k for i,p,k in rows if i<8))
        s["usage"].append(sum(k for i,p,k in rows if i==8))
    assert active is None and sorted(intervals)==sorted(map(int,v["detail"]))
    for j,s in intervals.items():
        x=v["detail"][str(j)]
        p=d["initial"][j]
        assert x["at"]==s["at"] and s["end"]<=x["full"]
        assert x["guest_rows"]==sum(s["usage"])
        c=len(d["base"][j])
        ids=d["candidates"][j]
        s.update(j=j,path=p,early=x["early"],duration=s["end"]-s["at"],
                 expired=s["at"]>d["arrivals"][j]+500)
        # No ideal benefit is counted for an incorrect guess. Restrict
        # analysis to three real saved positions with matching inputs.
        if len(ids)<3 or ids[1:3]!=d["reference"][j][c:c+2]:
            continue
        for method in ("serial","first","sweep"):
            for label,lag in (("ideal",0),("gap",1)):
                s[method+"_"+label]=run(s["steps"],p,method,lag)
            assert s[method+"_gap"]<=s[method+"_ideal"]
        kind=r["arm"].removeprefix("fifo_")
        if kind in ("serial","first","sweep"):
            assert x["early"]<=s[kind+"_ideal"]
    return list(intervals.values())


def analyze(root,numbers):
    counts={k:Counter() for k in ARMS if k!="fifo_full"}
    trace=[]
    profiles={}
    for n in numbers:
        d=json.loads((root/f"traffic{n}.json").read_text())
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        starts=Counter()
        for j in range(8,48):
            c=len(d["base"][j])
            p=d["initial"][j]
            seq=d["candidates"][j]
            assert len(p)==len(seq) and seq[0]==d["base"][j][-1]
            starts["R"+str(8*p[0])]+=1
            for i in (2,3,4):
                if len(seq)>=i:
                    starts["saved"+str(i)]+=1
                    starts["wrong"+str(i)]+=int(seq[1:i]!=d["reference"][j][c:c+i-1])
        profiles[n]=dict(starts=starts,references=len({tuple(q) for q in d["reference"]}),
                         tokens=sum(d["work"]))
        for r in d["runs"]:
            name=r["arm"]
            intervals=inspect(d,r,a["arms"][name][r["rep"]])
            for s in intervals:
                trace.append(dict(batch=n,arm=name,rep=r["rep"],**s))
                z=counts[name]
                z["visits"]+=1
                if "sweep_ideal" not in s:
                    continue
                z.update(eligible=1,ticks=len(s["steps"]),duration=s["duration"],actual=int(s["early"]==3),
                         expired=int(s["expired"]),less3=int(len(s["steps"])<3))
                for method in ("serial","first","sweep"):
                    for label in ("ideal","gap"):
                        key=method+"_"+label
                        z[key]+=int(s[key]==3)
    return dict(summary=counts,profiles=profiles,trace=trace)


def show(out):
    for key,title in (("dev","开发输入"),("new","留出输入")):
        if key not in out:
            continue
        if key=="new":
            print()
        print("## "+title)
        print()
        print("| 方法 | 暂存 | 三项输入匹配 | 调度前已超时 | 可用步数均值 | 少于三步 | 实际暂存确认三项 | 即时传输上界 逐项 / 先一 / 合并 | 每次换段空一步 逐项 / 先一 / 合并 |")
        print("|---|"+"---:|"*8)
        for k,v in out[key]["summary"].items():
            def row(label):
                return " / ".join(str(v[m+"_"+label]) for m in ("serial","first","sweep"))
            avg=f'{v["ticks"]/v["eligible"]:.1f}' if v["eligible"] else "—"
            print(f'| {k} | {v["visits"]} | {v["eligible"]} | {v["expired"]} | {avg} | {v["less3"]} | '
                  f'{v["actual"]} | {row("ideal")} | {row("gap")} |')


if __name__=="__main__":
    root,last=Path(sys.argv[1]),int(sys.argv[2])
    out=dict(dev=analyze(root,[75]))
    if last>=76:
        out["new"]=analyze(root,range(76,last+1))
    if "--table" in sys.argv:
        show(out)
    else:
        print(json.dumps(out,indent=2))
