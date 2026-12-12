"""Compare slot-release forecasts with full transfer and admission-only controls."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import json

from window_report import audit,IDENTITY,samples,combined,contrasts

ARMS="drain/path sany+reserve@3/path sany+order@3/path sany+eager@3/path sany+blind@3/path sanyfull+reserve@3/path sany+fifo@3/path sany+reservefifo@3/path sanyfull+eager@3/path sany+win@3/path sany+all@3/path slack@2/path".split()
PRIMARY="sany+reserve@3/path"


def report(root,last):
    assert 29<=last<=32
    total=Counter()
    cases={}
    pooled=defaultdict(lambda:defaultdict(list))
    sources=None
    for i in range(29,last+1):
        key=f"traffic{i}"
        path=root/(key+".json")
        d=json.loads(path.read_text())
        prior=json.loads((root/f"traffic{i-4}.json").read_text())
        for field in IDENTITY:
            assert d[field]==prior[field],field
        assert d["allocation"]["slots"]==d["cfg"]["cap"]==8
        assert d["allocation"]["rows"]==32
        if sources is None:
            sources=d["sources"]
        assert d["sources"]==sources and "traffic_reserve.py" in sources
        assert d["arms"]==ARMS and d["repeats"]==2
        assert [r["arm"] for r in d["runs"]]==ARMS+ARMS[::-1]
        a=audit(path)
        assert a==json.loads((root/(key+"_audit.json")).read_text())
        counts={k:a[k] for k in ("runs","outputs","swaps")}
        total.update(counts)
        group=str(d["cfg"]["length"])
        rows=samples(d,a)
        details={}
        for name,v in rows.items():
            if name in ARMS[:9]:
                for row,loans,xs in v:
                    # Every short guest has exactly one follow-up arrival,
                    # and no other activity can interrupt a running owner.
                    assert row["transfers"]==2*len(loans)
                    assert row["later_visits"]==0
                    assert sum(x["late12"] for x in xs)>=sum(x["late12"] for x in loans.values())
            details[name]=[sorted(loans) for _,loans,_ in v]
            pooled[group][name].extend(v)
        cases[key]=dict(**counts,sha256=sha256(path.read_bytes()).hexdigest(),
            arms={k:combined(v) for k,v in rows.items()},guests=details,
            primary_vs=contrasts(rows,PRIMARY))
    return dict(primary=PRIMARY,total=total,cases=cases,
        pooled={length:{k:combined(v) for k,v in rows.items()} for length,rows in pooled.items()})


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
