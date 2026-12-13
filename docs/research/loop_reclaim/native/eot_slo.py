"""Alternative scoring only. The original admission clock and policy are never retuned."""
import json
from pathlib import Path
import sys
from eot_policy import ARMS


def build(root,last):
    assert last in (95,96)
    rows=[]
    for n in range(95,last+1):
        d=json.loads((root/f"eot{n}.json").read_text())
        a=json.loads((root/f"eot{n}_audit.json").read_text())
        for r,x in zip(d["runs"],a["samples"],strict=True):
            # Required first-token allowance to deliver all prefixes at
            # each token increment. Keep the worst prefix, even if late.
            for inc in (75,100,150):
                window=[max(t-arrival-i*inc for i,t in enumerate(ts))
                        for ts,arrival in zip(r["times"],d["arrivals"],strict=True)]
                if inc==100:
                    assert [j for j,v in enumerate(window) if v<=500]==x["passed"]
                rows.append(dict(n=n,rep=r["rep"],arm=r["arm"],increment=inc,window=window,ms=x["ms"]))
    return rows


def table(rows):
    print("| 首项 ms | 每项增量 ms | "+" | ".join(ARMS)+" |")
    print("|"+"---:|"*(2+len(ARMS)))
    for inc in (75,100,150):
        for first in (300,500,750,1000):
            values=[]
            for k in ARMS:
                g=[v for v in rows if v["arm"]==k and v["increment"]==inc]
                hits=sum(t<=first for v in g for t in v["window"])
                rate=hits*1000/sum(v["ms"] for v in g)
                values.append(f"{hits} / {rate:.3f}")
            print(f"| {first} | {inc} | "+" | ".join(values)+" |")


if __name__=="__main__":
    rows=build(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(rows)
    else:
        print(json.dumps(rows,indent=2))
