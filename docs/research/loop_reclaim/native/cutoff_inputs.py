"""Freeze the cross-user transfer experiment on queues 105 and 106."""
import random
from pathlib import Path
import json
import sys
import eot_inputs as chats
from horizon import arrivals

BATCHES={105:(162,113,8),106:(163,0,8)}
ARMS=("fifo","arrival","flat_pack","depth","root_pack","depth_pack")


def batch(n):
    chats.PLAN[n]=BATCHES[n]
    return chats.inputs(n)[0]


def config(n,rep):
    assert n in BATCHES and rep in (0,1)
    seed=BATCHES[n][0]
    warm=[0,1,2,3]*6
    random.Random(seed*113+989).shuffle(warm)
    cells=[("exp",20),("delta",16),("delta",20),("exp",16)]
    arms=[]
    for r in range(4):
        for i in range(6):
            mode,cap=cells[(i+r)%4]
            name=ARMS[(i+3*(n-105))%6]
            arms.append(f"{mode}.{name}.{cap}")
    assert len(set(arms))==24
    return dict(n=24,initial=8,seed=seed,max_tokens=32,length=1024,warm=warm,
                tick_ms=40.,guard_ms=1250,arms=arms[::1-2*rep],repeats=1,horizon_ms=1050,
                cap=8,backed=True,order=rep)


def manifest(root):
    fp=set()
    seen=set()
    recent=set()
    for name in ("wire_inputs","gate_inputs"):
        for x in json.loads((root/(name+".json")).read_text()).values():
            fp.update(x["fp"])
            recent.update(x["ids"])
    for template,ids in (("traffic{:02}.json",range(1,94)),("eot{}.json",[94,95,96]),
                         ("weave{}.json",[97,98,99]),("sweep{:02}.json",[1,2])):
        for i in ids:
            d=json.loads((root/template.format(i)).read_text())
            fp.update(d["inputs"])
            seen.update(d["ids"])
    data={}
    for n in BATCHES:
        b=batch(n)
        tokens=b.fingerprints()
        assert len(set(tokens))==len(set(b.ids))==24 and fp.isdisjoint(tokens)
        assert recent.isdisjoint(b.ids)
        c=config(n,0)
        assert config(n,1)["arms"]==c["arms"][::-1]
        data[n]=dict(ids=b.ids,fp=tokens,old_questions=len(seen.intersection(b.ids)),
                     arrivals=arrivals(c["seed"],24,8,1050),cfg=c)
        fp.update(tokens)
        recent.update(b.ids)
    return data


if __name__=="__main__":
    print(json.dumps(manifest(Path(sys.argv[1])),indent=2))
