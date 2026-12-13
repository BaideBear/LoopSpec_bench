"""Optimistic assignment on a frozen admission and graph clock. n33 CPU only."""
from bisect import bisect_right
from itertools import permutations
import json
from pathlib import Path
import random
import sys
import warnings

import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint,linear_sum_assignment
from scipy.sparse import coo_matrix


def allowed(order,times,at,aging):
    left=set(range(len(at)))
    for t,j in zip(times,order,strict=True):
        if not (j in left and at[j]<=t):
            return False
        if aging and t-at[min(left)]>=1250 and j!=min(left):
            return False
        left.remove(j)
    return not left


def solve(times,at,hits,aging):
    # All jobs must be served including those missing a deadline. A later
    # arrival may not jump any older unserved job that has aged 1250 ms.
    n=len(at)
    assert times==sorted(times) and at==sorted(at)
    mask=np.less_equal(np.array(at)[None,:],np.array(times)[:,None])
    scores=np.asarray(hits,dtype=np.int32)
    if not aging:
        indices,chosen=linear_sum_assignment(np.where(mask,-scores,n+1))
        assert indices.tolist()==list(range(n))
        p=chosen.tolist()
    else:
        row,col,val,upper=[],[],[],[]
        def constraint(items,rhs):
            for v,c in items:
                row.append(len(upper))
                col.append(v)
                val.append(c)
            upper.append(rhs)
        for i in range(n):
            constraint([(i*n+j,1) for j in range(n)],1)
            constraint([(j*n+i,1) for j in range(n)],1)
        for i,t in enumerate(times):
            for j,a in enumerate(at):
                if t-a<1250:
                    break
                constraint([(i*n+k,1) for k in range(j+1,n)]+[(k*n+j,-1) for k in range(i)],0)
        A=coo_matrix((val,(row,col)),shape=(len(upper),n*n)).tocsc()
        lb=np.full(len(upper),-np.inf)
        lb[:2*n]=1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*threads")
            opt=milp(-scores.ravel().astype(float),integrality=1,
                     bounds=Bounds(0,mask.astype(float).ravel()),
                     constraints=LinearConstraint(A,lb,upper),
                     options=dict(mip_rel_gap=0.,threads=1,time_limit=10.))
        assert opt.success and opt.mip_gap<1e-7,opt.message
        p=opt.x.reshape(n,n).argmax(axis=1).tolist()
        assert abs(sum(int(scores[i,j]) for i,j in enumerate(p))+opt.fun)<1e-6
    assert allowed(p,times,at,aging)
    return dict(order=[j+8 for j in p],count=sum(int(scores[i,j]) for i,j in enumerate(p)))


def check():
    g=random.Random(22498)
    for _ in range(48):
        n=g.randint(2,6)
        at=sorted(g.randrange(0,3001,100) for j in range(n))
        t=sorted(x+g.randrange(0,2001,100) for x in at)
        h=[[int(g.random()<.5) for j in at] for x in t]
        for aging in (True,False):
            want=max(sum(h[i][j] for i,j in enumerate(p))
                     for p in permutations(range(n)) if allowed(p,t,at,aging))
            assert solve(t,at,h,aging)["count"]==want
    return 96


def case(d,r):
    at=d["arrivals"][8:]
    slots=[]
    graphs=[]
    end=[]
    for i,(t,entrants,done,moves,rows,stop) in enumerate(r["events"]):
        slots.extend((t,i,j-8) for j in entrants)
        if any(k for j,l,p,k in rows):
            graphs.append(i)
            end.append(stop)
    times=[x[0] for x in slots]
    actual=[x[-1] for x in slots]
    assert allowed(actual,times,at,True)
    # Each live position advances at most once per graph. Its first read
    # is strictly after initial allocation. Assume no rejections or later
    # waits, ideal transport, unlimited rows and all candidates survive.
    needed=[]
    for p,w in zip(d["initial"][8:],d["work"][8:],strict=True):
        needed.append([4-b for b in p]+list(range(5,5+w-len(p))))
    hits=[]
    for t,index,who in slots:
        start=bisect_right(graphs,index)
        row=[]
        for j,q in enumerate(needed):
            ideal=[end[start+s-1] if start+s<=len(end) else float("inf") for s in q]
            if j==who:
                assert all(x<=y for x,y in zip(ideal,r["times"][j+8],strict=True))
            row.append(int(all(x<=at[j]+500+i*100 for i,x in enumerate(ideal))))
        hits.append(row)
    fixed=sum(hits[i][j] for i,j in enumerate(actual))
    passed=sum(all(t<=a+500+i*100 for i,t in enumerate(ts))
               for a,ts in zip(at,r["times"][8:],strict=True))
    aged=solve(times,at,hits,True)
    open_order=solve(times,at,hits,False)
    assert passed<=fixed<=aged["count"]<=open_order["count"]<=40
    return dict(arm=r["arm"],rep=r["rep"],passed=passed,fixed=fixed,
                aged=aged["count"],free=open_order["count"],actual=[j+8 for j in actual],
                protected=aged["order"],unprotected=open_order["order"])


ARMS=("rank9","phase9","pool","strict","spend","lru20","plain20","old20","short9")


def report(root,last):
    rows=[]
    for n in range(91,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert d["status"]=="ok"
        for r in d["runs"]:
            rows.append(dict(n=n,**case(d,r)))
    return dict(brute_force=check(),rows=rows)


def show(data):
    for dev in (True,False):
        rows=[x for x in data["rows"] if (x["n"]==91)==dev]
        if not rows:
            continue
        if not dev:
            print()
        print(f'每组 {40*len(rows)//len(ARMS)} 次新到会话，'+("开发" if dev else "新输入"))
        print()
        print("| 方法 | 实测 | 原顺序理想推进 | 有老化保护最优顺序 | 仅要求已到达 | 执行差 | 调序差 | 去掉老化的额外差 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k in ARMS:
            a=[x for x in rows if x["arm"]==k]
            actual,fixed,aged,free=[sum(x[key] for x in a) for key in ("passed","fixed","aged","free")]
            print(f"| {k} | {actual} | {fixed} | {aged} | {free} | {fixed-actual} | {aged-fixed} | {free-aged} |")


if __name__=="__main__":
    root,last=Path(sys.argv[1]),int(sys.argv[2])
    if "--table" in sys.argv:
        data=json.loads((root/"spend_bound.json").read_text())
        assert len(data["rows"])==18*(last-90) and data["brute_force"]==96
        show(data)
    else:
        print(json.dumps(report(root,last),indent=2))
