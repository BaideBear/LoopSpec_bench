"""Cluster CPU audit for the first eight experiments with native checkpoints."""
from pathlib import Path
import json
import sys
from audit_frontier import audit


def summarize(root):
    summary={}
    matching=trials=0
    histories=set()
    recovered=set()
    inputs={}
    for i in range(1,9):
        f=root/f"frontier{i:02}.json"
        d=json.loads(f.read_text())
        a=audit(f)
        assert json.loads((root/f"frontier{i:02}_audit.json").read_text())==a
        trials+=len(d["runs"])
        matching+=a["matches"]
        histories.update(d["inputs"])
        recovered.update(d["inputs"][:d["cold"]])
        inputs[i]=d
        if i<6:
            continue
        means=a["means"]
        rows={}
        meta=d["snapshots"]
        hist=d["bytes"]["history"]
        for mode in ("restart","ids","root_ids","pair_ids","chain"):
            own=means[mode+"_path"]
            size=hist+meta[mode]["private"]
            values=dict(bytes=size,save_ms=meta[mode]["save_ms"],mean=own["cold_mean"])
            for other in ("ids","restart","root_ids","pair_ids","chain"):
                base=means[other+"_path"]
                cols=("cold1","cold2","cold4","cold8","cold16","cold_mean","cold_gapmax","hot16","drain")
                gains={c:round(100*(1-own[c]/base[c]),3) for c in cols}
                for c in ("cold1","cold2","cold_mean","cold16","drain"):
                    first=meta[other]["save_ms"]+base[c]
                    last=meta[mode]["save_ms"]+own[c]
                    gains["save_and_"+c]=round(100*(1-last/first),3)
                gains["more_bytes"]=round(100*(size/(hist+meta[other]["private"])-1),4)
                values["vs_"+other]=gains
            rows[mode]=values
        summary[f.name]=dict(length=d["length"],warm=d["warm"],modes=rows)
    assert inputs[3]["inputs"]==inputs[4]["inputs"] and inputs[3]["reference"]==inputs[4]["reference"]
    assert inputs[7]["ids"]==inputs[8]["ids"] and inputs[7]["inputs"]!=inputs[8]["inputs"]
    return dict(runs=trials,matched=matching,unique_inputs=len(histories),
                unique_resumed=len(recovered),partial_snapshots=summary)


if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2))
