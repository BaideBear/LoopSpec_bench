"""Cluster CPU. Recheck both studies, retaining best controls by metric."""
from collections import defaultdict
import json
from pathlib import Path
import sys

from audit_cadence import audit


def aggregate(root):
    loads={}
    unique=set()
    samples=defaultdict(set)
    outputs={}
    total=runs=0
    for series,count in (("cadence",2),("recycle",6)):
        for i in range(1,count+1):
            name=series+f"{i:02}"
            path=root/(name+".json")
            d=json.loads(path.read_text())
            checked=audit(path)
            runs+=checked["runs"]
            total+=checked["matched"]
            assert d["device"] and d["capacity"]==48
            for fingerprint,tokens in zip(d["inputs"],d["reference"],strict=True):
                # The cache split and exact graph shape are part of the reference.
                if fingerprint in outputs:
                    assert tokens==outputs[fingerprint]
                outputs[fingerprint]=tokens
                unique.add(fingerprint)
            samples[name]=set(d["inputs"])
            if series=="cadence" or i<5:
                continue
            controls={}
            arms=checked["means"]["saturated"]
            for k in ("ms","finish","gap95"):
                controls[k]=min((p for p in arms if p.endswith("_copy")),key=lambda p:arms[p][k])
            methods={}
            for p,r in arms.items():
                base=p.split("_")[0]+"_copy"
                methods[p]=dict(times_ms=[r[k] for k in controls],
                    vs_strong={k:round(100*(1-r[k]/arms[controls[k]][k]),3) for k in controls},
                    vs_same={k:round(100*(1-r[k]/arms[base][k]),3) for k in controls},
                    net=r["copy_ok"]+r["recycle_ok"]-arms[base]["copy_ok"],
                    extra=r["extra"])
            loads[name]=dict(best_copy=controls,methods=methods)
    assert samples["recycle02"]==samples["recycle03"]==samples["recycle05"]
    assert samples["recycle01"]==samples["recycle04"]
    independent=["cadence01","cadence02","recycle01","recycle02","recycle06"]
    assert sum(len(samples[k]) for k in independent)==len(unique)
    return dict(runs=runs,matched=total,distinct_prompts=len(unique),
                unique_positions=sum(map(len,outputs.values())),loads=loads)


if __name__=="__main__":
    print(json.dumps(aggregate(Path(sys.argv[1])),indent=2))
