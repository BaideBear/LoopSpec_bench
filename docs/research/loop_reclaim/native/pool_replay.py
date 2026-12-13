"""Replay actual per-request row groups. Never create counterfactual readouts."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

from pool_policy import Cache,ARMS,admissions
from audit_chain_runtime import update
from audit_rotation import p95


def source(d,r):
    assert r["arm"]=="slots" and r["checked"] and r["match"]
    paths=[x[:] for x in d["initial"]]
    tokens=[x[:] for x in d["candidates"]]
    done=[0]*48
    tape=[[] for _ in range(48)]
    owners=list(range(8))
    prices={}
    n=0
    for t,ops,_,_,_,rows,end in r["events"]:
        for i,j,kind in ops:
            assert kind=="enter"
            owners[i]=j
        if not rows:
            continue
        ids,ys=r["observations"][n]
        assert not ids
        o=0
        for i,p,k in rows:
            j=owners[i]
            assert p==paths[j]
            if not k:
                continue
            paths[j],tokens[j],out,_,bad=update(tokens[j],p,list(range(k)),ys[o:o+k],done[j],d["work"][j])
            o+=k
            assert r["times"][j][done[j]:done[j]+len(out)]==[end]*len(out)
            done[j]+=len(out)
            tape[j].append((p[:k],len(out),int(bad)))
        assert o==len(ys)
        prices.setdefault(o,[]).append(end-t)
        n+=1
    assert done==d["work"]
    cost={k:median(prices[min(prices,key=lambda u:(abs(u-k),u))]) for k in range(1,33)}
    copies={}
    prior=0
    for i,a,j,b,early,down,up,start,stop in r["transfers"]:
        assert not early and not down and (j,b) not in copies
        duration=stop-max(start,prior)
        assert duration>0
        copies[j,b]=(duration,up)
        prior=stop
    assert len(copies)==40*5
    for b in range(4):
        ms=median(copies[j,b][0] for j in range(8,48))
        for j in range(8):
            copies[j,b]=(ms,copies[8,b][1])
    return tape,cost,copies


def run(d,data,mode,factor):
    tape,cost,copies=data
    cursor=[0]*48
    paths={j:v[0][0][:] for j,v in enumerate(tape)}
    # Only the next recorded group is eligible. A partial group must
    # complete before the next decision on that stream is revealed.
    left=dict(enumerate(d["work"]))
    at=d["arrivals"]
    active=list(range(8))
    pending=set(range(8,48))
    cache=Cache(mode)
    times=[[] for _ in range(48)]
    finish=[]
    now=wait=port=0.
    uploaded=steps=split=failed=bytes_total=0
    def issue(t,j,b):
        nonlocal port,bytes_total
        length,size=copies[j,b]
        port=max(t,port)+length*factor
        bytes_total+=size
    while active or pending:
        assert cache.generation<2000
        for j in active[:]:
            if not left[j]:
                cache.retire(j)
                active.remove(j)
        queue=[j for j in sorted(pending) if at[j]<=now]
        entrants=admissions(mode,now,active,paths,left,queue,at,d["cfg"])
        for j in entrants:
            pending.remove(j)
            active.append(j)
            issue(now,j,-1)
        if not active:
            if pending:
                now=min(at[j] for j in pending)
            continue
        done=bisect_right(finish,now)
        ready=cache.ready(active,done)
        counts=cache.allocate(active,paths,ready)
        moves=cache.plan(active,paths,left,counts,done)
        for j,b,slot in moves:
            issue(now,j,b)
            finish.append(port)
            uploaded+=1
        assert uploaded==cache.serial
        cells=sum(counts.values())
        if not cells:
            assert done<len(finish),(mode,active,paths,ready,moves)
            wait+=finish[done]-now
            now=finish[done]
            continue
        now+=cost[cells]
        steps+=1
        for j,k in counts.items():
            if k==0:
                continue
            paths[j]=paths[j][k:]
            if paths[j]:
                split+=1
                continue
            _,n,bad=tape[j][cursor[j]]
            failed+=bad
            times[j].extend([now]*n)
            left[j]-=n
            cursor[j]+=1
            if left[j]:
                paths[j]=tape[j][cursor[j]][0][:]
    assert all(i==len(ts) for i,ts in zip(cursor,tape,strict=True))
    assert list(map(len,times))==d["work"]
    assert failed==sum(row[2] for s in tape for row in s)
    ms=max(now,port)
    hits=sum(all(t<=a+500+100*i for i,t in enumerate(row)) for row,a in zip(times,at,strict=True))
    return dict(arm=mode,factor=factor,hits=hits,ms=ms,rate=1000*hits/ms,steps=steps,
                p95=p95([times[j][-1]-at[j] for j in range(8,48)]),splits=split,
                wait=wait,bytes=bytes_total,loads=uploaded,reloads=cache.repeats,
                evictions=len(cache.drops),rejected=failed)


def replay(root):
    rows=[]
    for n in (82,83,84):
        d=json.loads((root/f"traffic{n}.json").read_text())
        for r in d["runs"]:
            if r["arm"]!="slots":
                continue
            data=source(d,r)
            for f in (1.,1.5,2.):
                for mode in ARMS:
                    rows.append(dict(batch=n,rep=r["rep"],actual_ms=r["ms"],**run(d,data,mode,f)))
    return rows


def table(rows):
    print("| 上传耗时倍数 | 策略 | 达标 / 288 | 每秒达标 | 平均排空 ms | 平均上传 GB | 重载段 / 轮 | 平均拆分 / 轮 |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for f in (1.,1.5,2.):
        for mode in ARMS:
            group=[x for x in rows if x["arm"]==mode and x["factor"]==f]
            assert len(group)==6
            def avg(key):
                return sum(x[key] for x in group)/len(group)
            print(f'| {f:.1f} | {mode} | {sum(x["hits"] for x in group)} | '
                  f'{1000*avg("hits")/avg("ms"):.3f} | {avg("ms"):.1f} | {avg("bytes")/1e9:.2f} | '
                  f'{avg("reloads"):.1f} | {avg("splits"):.1f} |')


if __name__=="__main__":
    rows=replay(Path(sys.argv[1]))
    if "--table" in sys.argv:
        table(rows)
    else:
        print(json.dumps(rows,indent=2))
