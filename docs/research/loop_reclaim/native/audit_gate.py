"""Replay readiness, suppression, stream ordering, byte counts and R32 outputs."""
from hashlib import sha256
from pathlib import Path
import json
import sys

from audit_rolling import run
from horizon import arrivals
from traffic import profile,checkpoints

from gate_events import GateTransfers, CHECK

ARMS=("joint_fifo","guarded_first","lead_guarded","predict_guarded",*CHECK)


def split_run(d,r):
    k=r["arm"]
    base="joint_fifo" if k=="joint_fifo" else "guarded"
    assert r["origin"]==base and k in ARMS
    if not k.startswith(("lead","predict")):
        assert not r["waves"] and not r["consumed"]
    if k not in CHECK:
        assert not r["gate_checks"] and not r["avoided"]
    return run(d,dict(r,arm=base,strategy=k),GateTransfers)


def audit(path):
    d=json.loads(path.read_text())
    c=d["cfg"]
    length=c["length"]
    assert d["status"]=="ok" and tuple(d["arms"])==ARMS
    assert c["n"]==24 and c["backed"] and c["initial"]==c["cap"]==8 and c["hot"]==2
    assert len(set(d["ids"]))==len(set(d["inputs"]))==48
    assert d["arrivals"]==arrivals(c["seed"],48,8,c["horizon_ms"])
    assert d["work"]==profile(c["seed"],48,8,2,c["pattern"])[1]
    assert checkpoints(c)==(d["stops"],d["committed_only"])
    assert d["initial"]==[([0] if j in d["committed_only"] else p) for j,p in enumerate(d["pre_drop"])]
    assert {"gate_bench.py","gate_window.py","split_window.py","split_policy.py"}<=d["sources"].keys()
    for name,digest in d["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest,name
    a=d["allocation"]
    assert a["slots"]==8 and a["rows"]==32 and a["logical"]==9
    assert a["final_band"]==36*length*21120 and a["prefix"]==(132*8+36)*length*21120
    assert a["private"]==10*64*132*21120 and a["extra_tail"]==133*64*21120
    assert d["peak"]>=a["live"]>=a["private"]+a["prefix"]
    groups={name:[] for name in ARMS}
    schedule=[(rep,k) for rep in range(d["repeats"]) for k in (ARMS if rep%2==0 else ARMS[::-1])]
    assert schedule==[(r["rep"],r["arm"]) for r in d["runs"]]
    for r in d["runs"]:
        groups[r["arm"]].append(split_run(d,r))
    return dict(runs=len(schedule),outputs=len(schedule)*sum(d["work"]),arms=groups)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
