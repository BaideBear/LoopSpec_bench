"""Re-audit raw trials on the cluster. No device access is needed."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from audit_rotation import audit, audit_run


def metrics(d,r):
    a=audit_run(d,r)
    m,n=d["m"],d["n"]
    t=r["times"]
    rot=t[:m]+t[n:]
    a.update(A_first=mean(x[0] for x in t[:m]),worst_first=max(x[0] for x in t),
             rot_meanmax=mean(max(v-u for u,v in zip(x,x[1:])) for x in rot),
             rot_pause=mean(max(v-u for u,v in zip([0]+x,x)) for x in rot),
             worst_pause=max(max(v-u for u,v in zip([0]+x,x)) for x in t),
             wire=a["up"]+a["down"])
    # Do not count a later turn toward the first 2/4 outputs of this one.
    # One tick can overshoot a quota and shrink the next window.
    starts={}
    spans=[]
    for stamp,changes,_ in r["switches"]:
        for slot,turn,used,_,_,incoming,_ in changes:
            if slot in starts:
                owner,begin,when=starts.pop(slot)
                end=used-len(d["base"][owner])
                spans.append([x-when for x in t[owner][begin:end]])
            j=slot+turn%2*n
            starts[slot]=(j,incoming-len(d["base"][j]),stamp)
    for j,begin,when in starts.values():
        spans.append([x-when for x in t[j][begin:]])
    assert all(x and x[0]>=0 for x in spans)
    assert abs(mean(x[0] for x in spans)-a["mean1"])<1e-6
    for k in [2,4]:
        xs=[x[k-1] for x in spans if len(x)>=k]
        a["turn"+str(k)]=mean(xs)
        a["size"+str(k)]=len(xs)
    return a


def run(paths):
    total=dict(verified=0,changes=0,runs=0)
    cases={}
    fingerprints=set()
    by_seed={}
    for path in paths:
        d=json.loads(path.read_text())
        result=audit(path)
        assert result==json.loads(path.with_name(path.stem+"_audit.json").read_text())
        assert d["readouts"]==["direct"]
        key=(d["seed"],d["length"],d["n"],d["m"],d["warm"],d["rounds"]*d["quantum"])
        ident=[d[k] for k in ("model","cohort","ids","inputs","initial","base","reference")]
        assert by_seed.setdefault(key,ident)==ident
        fingerprints.update(d["inputs"])
        for k in ("verified","changes"):
            total[k]+=result[k]
        total["runs"]+=len(d["runs"])
        groups=defaultdict(dict)
        for row in d["runs"]:
            groups[row["arm"]][row["rep"]]=metrics(d,row)
        means={}
        for arm,rows in groups.items():
            means[arm]={k:round(mean(r[k] for r in rows.values()),4) for k in rows[0]}
        delta={}
        def compare(target,arm):
            out={}
            for k in ("ms","mean_finish","mean1","turn2","turn4","hot_finish","rot_gap95",
                      "rot_meanmax","rot_pause","worst_pause","wire","worst_first","B_first"):
                raw=[100*(1-groups[target][j][k]/v[k]) for j,v in sorted(groups[arm].items())]
                out[k]=dict(paired=[round(x,4) for x in raw],mean=round(mean(raw),4))
            return out
        if "chain/path" in groups:
            delta={arm:compare("chain/path",arm) for arm in groups if arm!="chain/path"}
        # Match opening, snapshot, and schedule, varying only order or
        # readiness. Also measure the cost of the last saved positions.
        contrasts={}
        for suffix in ("","/one","/paced"):
            target="chain/path"+suffix
            if target not in groups:
                continue
            for ctrl in ("chain/page","chain/layer","pair_ids/path"):
                baseline=ctrl+suffix
                if baseline in groups:
                    contrasts[target+" vs "+baseline]=compare(target,baseline)
        for mode in ("chain","pair_ids"):
            target=mode+"/path/paced"
            for ctrl in ("descending","head2","rotate"):
                baseline=mode+"/"+ctrl+"/paced"
                if target in groups and baseline in groups:
                    contrasts[target+" vs "+baseline]=compare(target,baseline)
        for baseline in ("chain/head2/paced","chain/path/paced","chain/head2/paced/terminal",
                         "chain/head2/paced/free"):
            if baseline not in groups:
                continue
            for target in groups:
                if target.startswith("chain/head2/paced/") and target!=baseline:
                    contrasts[target+" vs "+baseline]=compare(target,baseline)
        cases[path.stem]=dict(raw_sha256=sha256(path.read_bytes()).hexdigest(),
            backed=d["backed"],q=d["quantum"],rounds=d["rounds"],m=d["m"],n=d["n"],
            length=d["length"],seed=d["seed"],means=means,matched_reduction_pct=contrasts,chain_path_reduction_pct=delta)
    return dict(total=total,unique_histories=len(fingerprints),cases=cases)


if __name__=="__main__":
    if len(sys.argv)<2:
        raise SystemExit("supply raw rotation files")
    print(json.dumps(run([Path(x) for x in sys.argv[1:]]),indent=2))
