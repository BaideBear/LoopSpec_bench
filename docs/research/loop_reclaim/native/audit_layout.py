"""CPU audit of on-device decode experiments with independent document assignments."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import json
from statistics import mean
import sys
from document_service import summarize


def audit(p):
    data = json.loads(p.read_text())
    assert data["status"] == "ok"
    ref, n, k = data["ar"], len(data["samples"]), data["positions"]
    assert len(set(data["samples"])) == n == len(set(data["input_digests"]))
    assert not ref["proposed"] and ref["solo"] and ref["width"] == 1
    assert len(ref["tokens"]) == n and all(len(row) == k for row in ref["tokens"])
    docs = data["doc_hashes"]
    for route in data["routes"].values():
        assert len(route) == n
        assert all(0 <= i < len(docs) for i in route)
        if data["workload"] == "copies":
            assert len(set(docs)) == 1
        elif data["workload"] == "mixed":
            assert len(set(docs)) == 3 and route == [i%3 for i in range(n)]
        else:
            assert len(set(docs)) == len(docs)
    expected = set(product(range(data["repeats"]),data["patterns"],data["routes"],data["arms"]))
    groups = defaultdict(list)
    times = {}
    for r in data["runs"]:
        pattern, layout, name = r["pattern"],r["layout"],r["name"]
        expected.remove((r["rep"],pattern,layout,name))
        arr = r["arrivals_ms"]
        assert times.setdefault(pattern,arr)==arr and sorted(arr)==arr and len(arr)==n
        assert r["tokens"] == ref["tokens"]
        assert r["rows"]["head"] == sum(r["head_roles"].values())
        assert r["head_roles"]["commit"] == n*k
        assert r["rows"]["core"] == 8*n*k+r["waste"]
        assert r["proposed"] == r["hits"] + r["rejected"]
        assert r["rows"]["pre"] == n*k+r["rejected"]
        assert r["ticks"] == len(r["groups"]) == r["calls"]["core"]
        assert sum(r["groups"]) <= r["packs"]["core"] <= r["rows"]["core"]
        if len(set(data["routes"][layout])) == n:
            assert r["packs"]["core"] == r["rows"]["core"]
        if name != "now":
            assert all(t%2 == 0 for t in r["admitted"])
            assert max(r["groups"]) <= 4 and r["calls"]["head"] <= r["ticks"] // 2
        for i,stamps in enumerate(r["emitted_ms"]):
            assert len(stamps)==k and stamps==sorted(stamps)
            assert arr[i]-.0001 <= r["admitted_ms"][i] <= stamps[0] <= stamps[-1] <= r["ms"]
        for key,j in [("first",0),("completion",-1)]:
            stats = summarize([ts[j]-arr[i] for i,ts in enumerate(r["emitted_ms"])])
            assert all(abs(v-r[key][s])<.0002 for s,v in stats.items())
        groups[(pattern,layout,name)].append(r)
    assert not expected
    out = {}
    for (pattern,layout,name),rows in sorted(groups.items()):
        def avg(fn):
            return round(mean(fn(r) for r in rows),3)
        out.setdefault(f"{pattern}/{layout}",{})[name] = dict(
            ms=avg(lambda r:r["ms"]), completion=avg(lambda r:r["completion"]["mean"]),
            first_p95=avg(lambda r:r["first"]["p95"]), gap_p95=avg(lambda r:r["gaps"]["p95"]),
            admission=avg(lambda r:mean(a-b for a,b in zip(r["admitted_ms"],r["arrivals_ms"]))),
            heads=avg(lambda r:r["calls"]["head"]), ticks=avg(lambda r:r["ticks"]),
            packs=avg(lambda r:r["packs"]["core"]), waste=avg(lambda r:r["waste"]))
    diffs = {}
    for cond,g in out.items():
        diffs[cond] = {mode:{key:round(100*(1-g["align"][key]/other[key]),2)
                             for key in ("ms","completion","first_p95","gap_p95")}
                       for mode,other in g.items() if mode!="align"}
    return dict(workload=data["workload"], runs=len(data["runs"]), matched=n*k*len(data["runs"]),
                prefix_tokens=data["doc_lengths"], by_condition=out, alignment_reductions=diffs)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
