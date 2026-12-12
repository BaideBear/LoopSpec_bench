"""Check paired slot limits on the same input and the same target outputs."""
import json
from pathlib import Path
import sys
from audit_cadence import audit


def check(left,right):
    a,b=[json.loads(f.read_text()) for f in (left,right)]
    for key in ("inputs","reference","schedules","capacity","prefix","suffix","limits",
                "model","cohort","device","torch","triton","sources","tail","ids"):
        assert a[key]==b[key],key
    assert a["slots"]==4 and b["slots"]==12
    summary={}
    matched=0
    for path in (left,right):
        stats=audit(path)
        matched+=stats["matched"]
        rows=stats["means"]["saturated"]
        summary[path.name]={}
        for base in ("four","eight"):
            copy=rows[base+"_copy"]
            extra=rows[base+"_fallback"]
            row={k+"_saved_pct":round(100*(1-extra[k]/copy[k]),3)
                 for k in ("ms","finish","gap95")}
            row["additional_accepted"]=extra["recycle_ok"]
            row["lost_copies"]=copy["copy_ok"]-extra["copy_ok"]
            row["net"]=row["additional_accepted"]-row["lost_copies"]
            row["additional_waste"]=extra["waste"]-copy["waste"]
            summary[path.name][base]=row
    return dict(inputs=len(a["ids"]),matched=matched,comparisons=summary)


if __name__=="__main__":
    groups=list(map(Path,sys.argv[1:]))
    assert groups and len(groups)%2==0
    pairs=[check(*groups[i:i+2]) for i in range(0,len(groups),2)]
    inputs=[x for f in groups[::2] for x in json.loads(f.read_text())["inputs"]]
    assert len(set(inputs))==len(inputs)
    print(json.dumps(pairs,indent=2))
