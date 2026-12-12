"""Paired comparisons across sparse checkpoints. Run on the cluster."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys
from audit_frontier import audit


def compare(path):
    d=json.loads(path.read_text())
    a=audit(path)
    assert d["snapshots"] and set(d["snapshots"])>={"chain","root","hint","restart"}
    sizes={k:d["bytes"]["history"]+v["private"] for k,v in d["snapshots"].items()}
    # Use identical input/output positions within a given checkpoint.
    times=defaultdict(list)
    for r in d["runs"]:
        key=r["snapshot"]+"_"+r["policy"]
        times[key].append(r["times"][:d["cold"]])
    def per_request(key):
        return [mean(map(mean,rs)) for rs in zip(*times[key],strict=True)]
    means=a["means"]
    comparisons={}
    for candidate in sorted(k for k in means if k.startswith("chain_")):
        arm=means[candidate]
        for base in sorted(k for k in means if not k.startswith("chain_")):
            diffs={k:round(100*(1-arm[k]/means[base][k]),3)
                   for k in ("cold1","cold2","cold4","cold8","cold16","cold_mean","cold_gapmax","hot16","drain")}
            diffs["faster"]=sum(c<b for c,b in zip(per_request(candidate),per_request(base)))
            comparisons[candidate+" vs "+base]=diffs
    baseline={k:min((b for b in means if not b.startswith("chain_")),key=lambda b:means[b][k])
              for k in ("cold1","cold4","cold_mean","cold16","hot16","drain")}
    return dict(verified=a["matches"],bytes=sizes,over_restart_pct=round(100*(sizes["chain"]/sizes["restart"]-1),4),
                best_other=baseline,pairs=comparisons)


if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1])),indent=2))
