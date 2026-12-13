"""Necessary FIFO bandwidth for the recorded readiness observations, in decimal GB/s."""
from pathlib import Path
from statistics import mean
import json
import sys


def constraints(r):
    release=[]
    prefix=[0]
    end_rows=[]
    band_count=[0]
    def submit(j,b,now):
        a,h,slot,size,begin,end=r["transfers"][len(release)]
        assert (a,h)==(j,b)
        release.append(now)
        prefix.append(prefix[-1]+size)
        if b>=0:
            band_count.append(len(release))
    for t,ent,done,moves,rows,end in r["events"]:
        assert done<len(band_count)
        for j in ent:
            submit(j,-1,t)
        for j,b,slot in moves:
            submit(j,b,t)
        # Even when ready() precedes compute, give this observation
        # the entire duration of its step. A wait must finish one more.
        done+=int(not any(k for j,l,p,k in rows))
        assert done<len(band_count)
        if done and (not end_rows or band_count[done]>end_rows[-1][0]):
            end_rows.append((band_count[done],end))
    assert len(release)==len(r["transfers"])
    end_rows.append((len(release),r["ms"]))
    assert sorted(end_rows)==end_rows and sorted(release)==release
    return release,prefix,end_rows


def solve(a,p,deadlines):
    # Until the last mandatory prefix, examine each possible start of
    # its final continuous interval of FIFO service.
    val,start,stop,deadline=max(((p[j]-p[i])/(due-a[i])/1e6,i,j,due)
             for j,due in deadlines for i in range(j))
    def check(bw):
        times=[0.]
        for i,t in enumerate(a):
            times.append(max(times[-1],t)+(p[i+1]-p[i])/(bw*1e6))
        return max(times[j]-due for j,due in deadlines)
    assert abs(check(val))<1e-6 and check(val*0.9999)>0
    return dict(minimum=val,interval=[start,stop],release=a[start],deadline=deadline,
                bytes=p[stop]-p[start],whole=p[-1]/deadlines[-1][1]/1e6,
                misses={b:max(0.,check(b)) for b in (24,28,32,36,40,44,48)})


def make(root):
    groups={}
    for n in (92,93):
        d=json.loads((root/f"stretch{n}.json").read_text())
        assert d["status"]=="ok"
        for r in d["runs"]:
            key=str(r["horizon_ms"])
            x=solve(*constraints(r))
            assert x["minimum"]+1e-7>=x["whole"]
            groups.setdefault(key,{}).setdefault(r["arm"],[]).append(
                dict(n=n,rep=r["rep"],**x))
    return groups


def table(gs):
    print("| 窗 ms | 策略 | 全期均值 GB/s | 就绪约束最低 GB/s，按批次和顺序 | 在 24 / 28 / 32 / 36 / 40 / 44 / 48 GB/s 下不可行的轮次 |")
    print("|---:|---|---:|---:|---:|")
    for h in sorted(gs):
        for k in ("phase9","strict","spend","wide","pool"):
            g=gs[h][k]
            assert len(g)==4
            peaks=" / ".join(f'{v["minimum"]:.2f}' for v in g)
            failed=" / ".join(str(sum(v["misses"][b]>1e-6 for v in g)) for b in g[0]["misses"])
            print(f'| {h} | {k} | {mean(v["whole"] for v in g):.2f} | {peaks} | {failed} |')


if __name__=="__main__":
    result=make(Path(sys.argv[1]))
    if "--table" in sys.argv:
        table(result)
    else:
        print(json.dumps(result,indent=2))
