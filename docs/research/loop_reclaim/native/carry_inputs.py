"""Fixed cold-start carryover treatment. All arms still speculate after resume."""
import random
from pathlib import Path
import json
import sys
import eot_inputs as chats
from horizon import arrivals

BATCHES={107:(164,8,8),108:(165,16,8)}
STATES=("all","tip","reset","short","fresh")
GATES=("root","full","prefix")
FORMATS=("delta","exp")


def batch(n):
    chats.PLAN[n]=BATCHES[n]
    return chats.inputs(n)[0]


def config(n,rep):
    assert n in BATCHES and rep in (0,1)
    seed=BATCHES[n][0]
    warm=[0,1,2,3]*6
    random.Random(seed*113+989).shuffle(warm)
    # Interleave the two representations. In each group of five the
    # order of execution gates rotates; the next cohort changes the offset.
    arms=[]
    for r in range(2):
        for t in range(3):
            for i in range(5):
                state=STATES[(i+2*t+2*(n-107))%5]
                gate=GATES[(STATES.index(state)+t+n-107)%3]
                m=FORMATS[(i+t+r+n-107)%2]
                arms.append(f"{m}.{state}.{gate}.20")
    assert set(arms)=={f"{m}.{s}.{g}.20" for m in FORMATS for s in STATES for g in GATES}
    return dict(n=24,initial=8,seed=seed,max_tokens=32,length=1024,warm=warm,
                tick_ms=40.,guard_ms=1250,arms=arms[::1-2*rep],repeats=1,horizon_ms=1050,
                cap=8,backed=True,order=rep)


def manifest(root):
    fp=set()
    seen=set()
    recent=set()
    for name in ("wire_inputs","gate_inputs","cutoff_inputs"):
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
