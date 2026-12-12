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
        assert t==sorted(set(t))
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
    for stop,live,new,pref,dec,pre,head,paused,sent in ticks:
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
    if r["policy"] in ("late","late_free","mode24"):
        stamps={s[0]:i for i,s in enumerate(ticks)}
        gaps=[stamps[ts[1]]-stamps[ts[0]] for ts in r["times"]]
        assert set(gaps)<={3,4}
        assert gaps.count(3)==stats["early_kept"]<=stats["early_tried"]<=n
        assert stats["early_tried"]==stats["free_rows"]+stats["prompt_loans"]+stats["decode_loans"]
        assert stats["previews"]==(0 if r["policy"]=="mode24" else n)
        if r["policy"]=="mode24":
            assert stats["forecast_hits"]==sum(x==y[0] for x,y in zip(d["calibration"]["guesses"],d["reference"],strict=True))
    assert sum(t[3] for t in ticks)==4*known
    assert sum(t[4] for t in ticks)==4*(total-n)+stats["waste"]
    assert sum(t[5] for t in ticks)==total-n+known+stats["rejected"]-stats["unstarted"]
    assert r["rows"]==dict(pre=sum(t[5] for t in ticks),core=2*sum(t[3]+t[4] for t in ticks),
                           head=sum(t[6] for t in ticks))
    assert r["calls"]==dict(pre=sum(ceil(t[5]/cap) for t in ticks),
                             core=2*sum(ceil((t[3]+t[4])/cap) for t in ticks),
                             head=sum(ceil(t[6]/cap) for t in ticks))
    if r["policy"] not in ("all","trim","chunk16","chunk32","pinned"):
        assert r["calls"]["core"]==2*len(ticks)
    forecast={}
    if "chains" in r:
        from document_deadline import width
        states=r["chains"]
        assert len(states)==len(ticks)
        for i,step in enumerate(states):
            for idx,remaining,depths in step:
                assert 1<=len(depths)<=4 and len(depths)<=remaining<=d["limits"][idx]-1
                assert depths==sorted(set(depths),reverse=True) and 0<=depths[-1]<=depths[0]<4
            if r["policy"] in ("project","balance","wave","shortest","constant","aging",
                               "short_left","short_fair","short_block"):
                assert sum(len(s[2]) for s in step)==ticks[i][4]
        for delta in (1,2,4,8):
            naive=[]
            exact=[]
            for i,current in enumerate(states[:-delta]):
                if not current or not ticks[i][3]:
                    continue
                later={idx:len(ds) for idx,_,ds in states[i+delta]}
                target=sum(later.get(idx,0) for idx,_,_ in current)
                naive.append(abs(sum(len(ds) for _,_,ds in current)-target))
                exact.append(abs(sum(width(left,ds,delta) for _,left,ds in current)-target))
            if naive:
                forecast["flat_mae_"+str(delta)]=mean(naive)
                forecast["model_mae_"+str(delta)]=mean(exact)
    s=r["ms"]/1000
    slo={f"{f}/{g}":sum(x<=f and y<=g for x,y in zip(ttft,worst))/s
         for f,g in product((500,1000,2000),(100,150,250))}
    return dict(ms=r["ms"],tps=total/s,admit=mean(queue),ttft=mean(ttft),first95=p95(ttft),
                gap95=p95(gaps),worst95=p95(worst),finish=mean(lat),finish95=p95(lat),
                peak_gap=max(worst),ticks=len(ticks),core=r["calls"]["core"],pre=r["calls"]["pre"],
                head=r["calls"]["head"],waste=stats["waste"],held=stats["held_quantum"],
                accepted_held=stats["accepted_held"],evicted=stats["evicted"],
                overlap=stats["overlap_chunks"],paused=sum(t[7] for t in ticks),
                prompt_pauses=stats["prompt_pauses"],fill=r["rows"]["core"]/(cap*r["calls"]["core"]),
                **slo,**forecast)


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
