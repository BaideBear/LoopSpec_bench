"""Measure prefix deadlines from arrival. Delaying a token cannot improve them."""
from collections import defaultdict
from pathlib import Path
import json
import sys

from suspend_report import buffer

CLOCKS=(40,50,75,100,125,150,175,200,225,250,300,375,500,750)
ORDER="sany+order@3/path"
NEED="sany+need@3/path"


def pace(times,arrival):
    # With k starting at zero, t[k] <= arrival + 500 + k * pace.
    # A missed first token is infeasible for every finite slope.
    if times[0]>arrival+500:
        return None
    return max(0.,max((t-arrival-500)/k for k,t in enumerate(times) if k))


def feasible(p,x):
    return p is not None and p<=x


def check(d,r):
    xs=[pace(ts,a) for ts,a in zip(r["times"],d["arrivals"],strict=True)]
    for x in CLOCKS:
        for j,ts in enumerate(r["times"]):
            assert feasible(xs[j],x)==all(t<=d["arrivals"][j]+500+i*x for i,t in enumerate(ts))
    return xs


def report(root,last):
    results={}
    for key,first,end,arms in (("prepared",61,62,("joint_fifo",NEED,ORDER,"prefetch")),
                               ("short",63,64,("bridge","retain","path",ORDER,"immediate","pick_bridge")),
                               ("pressure",65,last,("bridge","retain","path",ORDER,"immediate","pick_bridge"))):
        ticks=defaultdict(float)
        vals=defaultdict(list)
        held=[]
        by_batch={}
        for n in range(first,end+1):
            d=json.loads((root/f"traffic{n}.json").read_text())
            a=json.loads((root/f"traffic{n}_audit.json").read_text())
            for r in d["runs"]:
                name=r["arm"]
                if name not in arms:
                    continue
                xs=check(d,r)
                rep=r["rep"]
                if key=="prepared":
                    row=by_batch.setdefault(n,{}).setdefault(name,dict(new=[0]*len(CLOCKS),middle=[0]*len(CLOCKS)))
                    for k,x in enumerate(CLOCKS):
                        row["new"][k]+=sum(feasible(p,x) for p in xs[8:])
                        row["middle"][k]+=sum(feasible(p,x) for p in xs[16:40])
                ticks[name]+=r["ms"]/1000
                vals[name].extend(xs)
                if key=="prepared" or name not in ("bridge","retain","immediate"):
                    continue
                pauses=a["arms"][name][rep]["pauses"]
                for p in pauses:
                    j=p["id"]
                    held.append(dict(batch=n,rep=rep,arm=name,id=j,position=p["position"],
                                     pace=xs[j],confirm=p["confirm"]))
                for kind in (["one","pause","on_switch"] if name=="retain" else
                             ["immediate_hold"] if name=="immediate" else []):
                    out=buffer(r["times"],pauses,kind)
                    for orig,ts,arrival in zip(xs,out,d["arrivals"],strict=True):
                        new=pace(ts,arrival)
                        assert (new is None and orig is None) or (new is not None and new>=orig)
        assert len(set(map(len,vals.values())))==1
        table={}
        for name in arms:
            xs=vals[name]
            counts=[sum(feasible(p,x) for p in xs) for x in CLOCKS]
            table[name]=dict(counts=counts,rate=[v/ticks[name] for v in counts])
        # Paired, per-history wins and losses at each exploratory grid point.
        left,right=arms[:2]
        pairs=list(zip(vals[left],vals[right],strict=True))
        wins=[sum(feasible(a,x) and not feasible(b,x) for a,b in pairs) for x in CLOCKS]
        losses=[sum(feasible(b,x) and not feasible(a,x) for a,b in pairs) for x in CLOCKS]
        assert all(u-v==g-h for u,v,g,h in zip(table[left]["counts"],table[right]["counts"],wins,losses))
        results[key]=dict(size=len(pairs),grid=CLOCKS,arms=table,primary=left,baseline=right,
                          gains=wins,losses=losses,paused=held,prepared_detail=by_batch)
    return results


def tables(out):
    print("# 固定前缀期限的达标次数")
    print()
    print("每列是从第二项起、每项增加的时间预算，单位为 ms。第一项均限 500 ms。正反序分开计入。")
    for k,title in (("prepared","第 61–62 批，含已保存草稿"),("short","第 63–64 批，全部从 R0 开始"),
                    ("pressure","人为选择的长请求压力组")):
        group=out[k]
        print()
        print(f'## {title}，每种方法 {group["size"]} 次会话')
        print()
        print("| 方法 | "+" | ".join(map(str,CLOCKS))+" |")
        print("|---|"+"---:|"*len(CLOCKS))
        for name,row in group["arms"].items():
            label={ORDER:"order",NEED:"need"}.get(name,name)
            print("| "+label+" | "+" | ".join(map(str,row["counts"]))+" |")
        for name,label in (("gains","首行比次行多达标"),("losses","首行比次行少达标")):
            print("| "+label+" | "+" | ".join(map(str,group[name]))+" |")


if __name__=="__main__":
    out=report(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        tables(out)
    else:
        print(json.dumps(out,indent=2))
