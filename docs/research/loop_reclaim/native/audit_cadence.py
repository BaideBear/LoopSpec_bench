"""Independent accounting and finite-queue service measures. Cluster CPU."""
from collections import Counter, defaultdict
from itertools import product
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys


def p95(xs):
    return sorted(xs)[ceil(.95*len(xs))-1]


def check(d,r):
    assert d["reference"]==r["tokens"]
    n=d["requests"]
    a=d["schedules"][r["pattern"]]
    slots,cap=d["slots"],d["capacity"]
    assert slots==r["slots"] and len(a)==n and a==sorted(a) and a[0]==0
    assert len(r["admitted"])==len(r["times"])==len(r["used"])==n
    assert r["admitted"]==sorted(r["admitted"])
    departures=Counter()
    occupied={}
    ttft,lat,worst,gaps,queue=[],[],[],[],[]
    for i,t in enumerate(r["times"]):
        u=r["used"][i]
        admit=r["admitted"][i]
        assert 0<=u<slots and len(t)==d["limits"][i]
        assert occupied.get(u,0)<=admit and a[i]-.0001<=admit<t[0]<=t[-1]<=r["ms"]
        assert t==sorted(t)
        occupied[u]=t[-1]
        departures[t[-1]]+=1
        queue.append(admit-a[i])
        ttft.append(t[0]-a[i])
        lat.append(t[-1]-a[i])
        seg=[y-x for x,y in zip(t,t[1:])]
        gaps.extend(seg)
        worst.append(max(seg))
    ticks=r["ticks"]
    bytime=Counter(t for seq in r["times"] for t in seq)
    resident=0
    previous=-1
    idx=0
    for stop,live,new,pref,dec,pre,head,paused,sent,q,p2,d2 in ticks:
        assert q in (1,2) and (q==2 or p2+d2==0)
        assert 0<=p2<=pref and 0<=d2<=dec and pref+dec<=cap
        assert dec<=head and (dec or q==2)
        assert previous<stop and bytime.pop(stop,0)==sent
        assert new+resident==live<=slots and pref+dec>=1
        assert 0<=head<=pref+dec and 0<=pre<=pref+dec
        for _ in range(new):
            assert previous<=r["admitted"][idx]<stop
            idx+=1
        resident=live-departures[stop]
        previous=stop
    assert not bytime and resident==0 and idx==n
    total=sum(d["limits"])
    known=sum(d["suffix"])
    stats=Counter(r["stats"])
    assert stats["proposed"]==stats["accepted"]+stats["rejected"]
    assert stats["fast"]==sum(t[9]==1 for t in ticks)
    assert stats["changes"]==sum(u[9]!=v[9] for u,v in zip(ticks,ticks[1:]))
    assert stats["parked"]==sum(t[4]-t[11] for t in ticks if t[9]==2)
    assert stats["simultaneous"]==gaps.count(0)
    assert sum(t[3]+t[10] for t in ticks)==8*known
    assert sum(t[4]+t[11] for t in ticks)==8*(total-n)+stats["waste"]
    assert sum(t[5] for t in ticks)==total-n+known+stats["rejected"]-stats["unstarted"]
    assert r["rows"]==dict(pre=sum(t[5] for t in ticks),
                           core=sum(t[3]+t[4]+t[10]+t[11] for t in ticks),
                           head=sum(t[6] for t in ticks))
    assert r["calls"]==dict(pre=sum(int(t[5]>0) for t in ticks),
                            core=len(ticks)+sum(t[10]+t[11]>0 for t in ticks),
                            head=sum(int(t[6]>0) for t in ticks))
    for src in ("copy","recycle"):
        assert stats[src+"_tries"]==stats[src+"_kept"]+stats[src+"_lost"]
        assert stats[src+"_kept"]<=stats["accepted"]
        assert stats[src+"_lost"]<=stats["rejected"]
    s=r["ms"]/1000
    slo={}
    for f,g in product((500,1000,2000),(100,150,250)):
        slo[f"max_{f}/{g}"]=sum(x<=f and y<=g for x,y in zip(ttft,worst))
        slo[f"by_{f}/{g}"]=sum(all(v-start<=f+j*g for j,v in enumerate(ts))
                                for start,ts in zip(a,r["times"]))
    return dict(ms=r["ms"],tps=total/s,admit=mean(queue),ttft=mean(ttft),first95=p95(ttft),
                gap95=p95(gaps),worst95=p95(worst),finish=mean(lat),finish95=p95(lat),
                peak_gap=max(worst),ticks=len(ticks),core=r["calls"]["core"],pre=r["calls"]["pre"],
                head=r["calls"]["head"],waste=stats["waste"],held=stats["held"],
                extra=stats["waste"]/(8*(total-n)),accepted_held=stats["accepted_held"],
                fast=stats["fast"],changes=stats["changes"],parked=stats["parked"],
                simultaneous=stats["simultaneous"],discarded=stats["discarded_mature"],
                paused=sum(t[7] for t in ticks),fill=r["rows"]["core"]/(cap*r["calls"]["core"]),
                copy=stats["copy_tries"],copy_ok=stats["copy_kept"],
                recycle=stats["recycle_tries"],recycle_ok=stats["recycle_kept"],**slo)


def audit(path):
    d=json.loads(path.read_text())
    assert d["status"]=="ok"
    n=d["requests"]
    assert n==len(set(d["ids"]))==len(set(d["inputs"]))==len(d["reference"])==len(d["limits"])
    assert len(d["suffix"])==len(d["prefix"])==n and all(d["suffix"])
    assert [len(v) for v in d["reference"]]==d["limits"]
    keys=set(product(d["schedules"],d["policies"],range(d["repeats"])))
    runs=defaultdict(list)
    for r in d["runs"]:
        keys.remove((r["pattern"],r["policy"],r["rep"]))
        runs[(r["pattern"],r["policy"])].append(check(d,r))
    assert not keys
    result={}
    for (pattern,name),rows in runs.items():
        result.setdefault(pattern,{})[name]={k:round(mean(x[k] for x in rows),4) for k in rows[0]}
    return dict(matched=sum(d["limits"])*len(d["runs"]),runs=len(d["runs"]),means=result)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
