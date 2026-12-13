"""An optimistic, order-independent upper bound for on-time returning streams.

Only the 4 loop bands have a cost. Ignore the private copy, device work, warm
streams, memory capacity, and scheduling order. Grant every paused node full
credit even if it will be rejected. Do not use achieved admission/issue times.
"""
from itertools import combinations,permutations
import json
from pathlib import Path
from random import Random
import sys

from eot_inputs import digest
from wire_live_audit import sizes
from wire_demand import bound
from wire_policy import UNIFORM


def required(path,length):
    # Output i (zero based) needs a final-depth input at position i.
    # It can inherit at most the paused depth at that same position.
    # After the first rejection, the true dependency can only grow.
    assert 1<=length and path==sorted(set(path),reverse=True) and 0<=min(path)<=max(path)<4
    index={}
    for i in range(min(length,len(path)+1)):
        for b in range(path[i] if i<len(path) else 0,4):
            index.setdefault(b,i)
    return index


def ceiling(users,edges,cap):
    # For each interval take the h lightest request demands. Charge none
    # of the largest transaction in the entire interval (one free start).
    assert all(a<d and v>0 and j in users for j,a,d,v in edges)
    best=dict(upper=len(users),witness=None)
    for lo in sorted({a for j,a,d,v in edges}):
        cost={j:0 for j in users}
        free=0
        groups={}
        for j,a,d,v in edges:
            if a>=lo:
                groups.setdefault(d,[]).append((j,v))
        for hi in sorted(groups):
            for j,v in groups[hi]:
                cost[j]+=v
                free=max(free,v)
            allowed=cap*1e6*(hi-lo)
            total=0
            for h,v in enumerate(sorted(cost.values()),1):
                total+=v
                if total-free>allowed+1:
                    margin=total-free-allowed
                    if h-1<best["upper"] or (h-1==best["upper"] and margin>best["witness"]["margin"]):
                        best=dict(upper=h-1,witness=dict(lo=lo,hi=hi,h=h,total=total,
                            free=free,allowed=allowed,margin=margin,per_request=cost.copy()))
                    break
    return best


def test():
    assert required([3,1],1)=={3:0}
    assert required([3,1],2)=={3:0,1:1,2:1}
    assert required([3,1],3)=={3:0,1:1,2:1,0:2}
    assert required([0],1)==dict.fromkeys(range(4),0)
    rng=Random(98)
    cases=tried=feasible=cuts=0
    for n in range(1,5):
        users=list(range(n))
        for _ in range(45):
            edges=[]
            for j in users:
                a=rng.randrange(4)
                for i in range(1+int(j<2)):
                    edges.append((j,a,a+rng.randrange(1,6),10**6*rng.randrange(1,6)))
            certificate=ceiling(users,edges,1)
            high=certificate["upper"]
            cuts+=int(high<n)
            # Compare to enumeration over all subsets AND all issue orders.
            achieved=0
            for m in range(1,n+1):
                for chosen in combinations(users,m):
                    for seq in permutations([t for t in edges if t[0] in chosen]):
                        tried+=1
                        now=0
                        for j,a,d,v in seq:
                            issue=max(a,now)
                            if issue>d:
                                break
                            now=issue+v/1e6
                        else:
                            achieved=max(achieved,m)
                            feasible+=1
            assert achieved<=high
            cases+=1
    assert 0<cuts<cases
    print("Instances",cases,"subsets with ordered jobs",tried,"feasible",feasible,"nontrivial bounds",cuts)


def analyze(root,tag):
    f=root/f"wire{tag}.json"
    data=json.loads(f.read_text())
    audit=json.loads((root/f"wire{tag}_audit.json").read_text())
    assert f.name==audit["file"] and audit["sha256"]==digest(f)
    sz=sizes(data)
    users=list(range(8,24))
    at=data["arrivals"]
    index={j:required(data["initial"][j],len(data["reference"][j])) for j in users}
    checked=0
    for r in data["runs"]:
        # Position deadlines must be met by the observed issues even on
        # paths where a proposal was actually overwritten or suppressed.
        issued={(j,b):start for (j,b,*_),(offer,start,stop,volume)
                in zip(r["transfers"],r["issues"],strict=True)}
        for j in users:
            for b,i in index[j].items():
                assert at[j]<=issued[j,b]<=r["times"][j][i]
                checked+=1
    data20={r["policy"]:r for r in data["runs"] if r["rate"]==20}
    tx=data20["delta"]["times"]
    masks={}
    for mode in UNIFORM:
        r=data20[mode]
        weight={(j,b):sz[j,b,mode] for j in users for b in index[j]}
        # What rate is necessary just to match the actual delta outputs?
        # Also record the stricter case that retains the private transaction.
        jobs=[(at[j],tx[j][index[j][b]],v) for (j,b),v in weight.items()]
        private=[(at[j],tx[j][0],v) for j,b,_,v,*_ in r["transfers"] if b==-1]
        assert len(private)==len(users)
        calendar=dict(bands=bound(jobs),with_private=bound(jobs+private))
        scores=[]
        for first in (300,500,750,1000):
            for inc in (75,100,150):
                edges=[(j,at[j],at[j]+first+index[j][b]*inc,v) for (j,b),v in weight.items()]
                res=ceiling(users,edges,20)
                hits=[j for j in users if all(t<=at[j]+first+i*inc for i,t in enumerate(r["times"][j]))]
                assert len(hits)<=res["upper"]
                if (first,inc)==(500,100):
                    check,=[x for x in audit["samples"] if x["arm"]==mode and x["cap"]==20]
                    assert len(hits)==check["cold_hits"]
                scores.append(dict(first=first,inc=inc,hits=len(hits),**res))
        masks[mode]=dict(calendar=calendar,scores=scores)
    return dict(tag=tag,sha256=audit["sha256"],checked=checked,index=index,methods=masks)


def table(report):
    print("# 允许任意调度时，新到请求有多少能全程按时交付\n")
    print("相同暂停状态、到达及 R32 目标，20 GB/s 主机提交限额。每格为实测达标数 / 必要条件给出的上界。")
    print("只计算 16 个新到请求，忽略私有状态传输和所有计算。上界不承诺存在这样的调度。")
    for result in report:
        print("\n## "+result["tag"]+"\n")
        rows=result["methods"]
        print("| 首项 ms | 增量 ms | "+" | ".join(rows)+" |")
        print("|"+"---:|"*(2+len(rows)))
        for i,t in enumerate(rows["kv"]["scores"]):
            line=[row["scores"][i] for row in rows.values()]
            print(f'| {t["first"]} | {t["inc"]} | '+" | ".join(f'{x["hits"]} / {x["upper"]}' for x in line)+" |")
        print("\n### 保持差分 KV 的所有实际输出交付时刻所需的速率下界\n")
        print("允许比实测早交付。第一列忽略私有交易，第二列要求连同私有状态整笔提交。单位 GB/s。\n")
        print("| 方法 | 只计循环段 | 加私有传输 |")
        print("|---|---:|---:|")
        for name,row in rows.items():
            c=row["calendar"]
            print(f'| {name} | {c["bands"]["gbs"]:.3f} | {c["with_private"]["gbs"]:.3f} |')


if __name__=="__main__":
    if "--test" in sys.argv:
        test()
    else:
        res=[analyze(Path(sys.argv[1]),t) for t in sys.argv[2:] if t!="--table"]
        assert res
        if "--table" in sys.argv:
            table(res)
        else:
            print(json.dumps(res,indent=2))
