"""Offline lower bounds for first resumed delivery. No schedule or speedup claims."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median
import json
import sys

from audit_traffic import audit


def bound(d):
    c=d["cfg"]
    assert c["initial"]==8 and len(d["inputs"])==24
    jobs=range(c["initial"],len(d["inputs"]))
    a=d["arrivals"]
    unit=c["length"]*21120
    full=132*unit
    save={j:32*unit*d["initial"][j][0] for j in jobs}
    eligible=[j for j in jobs if d["initial"][j][0]==3]
    windows=[]
    for l in sorted({a[j] for j in jobs}):
        for u in sorted({a[j] for j in jobs if a[j]>=l}):
            ix=[j for j in jobs if l<=a[j]<=u]
            width=u+500-l
            windows.append((l,u+500,ix,width))
    # For any subset with release and first deadline inside a window:
    # all but at most one contiguous full H2D must have finished the full
    # prefix. Last one still needs the root. Ignore all short tails, other
    # streams and computation, so this is only a necessary condition.
    def peak(thin):
        def demand(ids):
            baseline=len(ids)*full
            return baseline-sum(save[j] for j in ids if j in thin)-max(
                (save[j] for j in ids if j not in thin),default=0)
        rate,l,u,payload,ids=max((b/span/1e6,l,u,b,ix)
            for l,u,ix,span in windows for b in [demand(ix)])
        return dict(required_GB_s=round(rate,5),window_ms=[l,u],ids=ids,
                    GB=round(payload/1e9,6),partial_ids=sorted(thin))
    best=[]
    for count in range(len(eligible)+1):
        best.append(min((peak(set(chosen)) for chosen in combinations(eligible,count)),
                        key=lambda v:v["required_GB_s"]))
    assert all(y["required_GB_s"]<=x["required_GB_s"] for x,y in zip(best,best[1:]))
    roots=peak(set(jobs))
    assert roots["required_GB_s"]<=best[-1]["required_GB_s"]
    rates={}
    for bw in (32,40,48,56,64):
        rates[str(bw)]=next((i for i,x in enumerate(best) if x["required_GB_s"]<=bw),None)
    return dict(eligible=eligible,whole=best[0],r24=best[-1],all_roots=roots,
                min_r24_at_GB_s=rates,best_by_count=best)


def observed(d):
    # The release-ready interval includes copy queueing. Subtract previously
    # enqueued work still active on the load stream, but retain wait/launch
    # overhead. All k>=0 events are equal-sized uncompressed full bands.
    sizes=set()
    data=defaultdict(list)
    for r in d["runs"]:
        prev=0
        for _,_,_,k,early,_,up,release,ready in r["transfers"]:
            if k>=0:
                assert not early
                sizes.add(up)
                duration=ready-max(release,prev)
                assert duration>0
                data[r["arm"]].append(up/duration/1e6)
            prev=ready
    assert sizes=={32*d["cfg"]["length"]*21120}
    def summary(xs):
        return dict(n=len(xs),median=round(median(xs),4),p95=round(sorted(xs)[int(.95*len(xs))],4),
                    max=round(max(xs),4))
    return dict(bytes=next(iter(sizes)),all_bands=summary([v for xs in data.values() for v in xs]),
                per_arm={name:summary(xs) for name,xs in data.items()})


def report(root):
    result={}
    for i in (21,22,23,24):
        path=root/f"traffic{i}.json"
        d=json.loads(path.read_text())
        assert audit(path)==json.loads((root/f"traffic{i}_audit.json").read_text())
        assert d["allocation"]["slots"]==8
        for r in d["runs"]:
            # First admission of each newcomer is contiguous, starting
            # with the non-loop layers and followed by four whole bands.
            by_id={}
            for n,x in enumerate(r["transfers"]):
                j=x[2]
                if j<8 or j in by_id:
                    continue
                xs=r["transfers"][n:n+5]
                assert all(y[2]==j for y in xs)
                assert xs[0][3]==-1 and {y[3] for y in xs[1:]}==set(range(4))
                by_id[j]=n
            assert len(by_id)==16
        result[path.stem]=dict(bound=bound(d),observed_GB_s=observed(d))
    return result


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1])),indent=2))
