"""CPU tests for admissible paths, row pressure, gate labels and historical prefix traces."""
from itertools import combinations
from pathlib import Path
from random import Random
import json
import sys

from eot_inputs import digest
from gate_policy import GATES,Gated,MODES,config
from gate_audit import Reference,row,reject_edits
from wire_live_audit import sizes


def unit():
    paths=[list(p) for width in range(1,5) for p in combinations(range(3,-1,-1),width)]
    assert len(paths)==15
    singles=multi=pressure=0
    for gate in GATES:
        tested=Gated("blind9",gate)
        ref=Reference("blind9",gate)
        for p in paths:
            for mask in range(16):
                out=tested.allocate([7],{7:p},{7:mask})
                assert out==ref.allocate([7],{7:p},{7:mask})
                singles+=1
        rng=Random(103)
        for i in range(4000):
            active=rng.sample(range(24),rng.randint(1,9) if i%3 else 9)
            ps={j:rng.choice(paths) if i%3 else paths[-1] for j in active}
            masks={j:rng.randrange(16) if i%3 else 15 for j in active}
            if i%3==0 and i%2:
                masks[active[-1]]=rng.randrange(15)
            tested.generation=ref.generation=rng.randint(0,2047)
            out=tested.allocate(active,ps,masks)
            assert out==ref.allocate(active,ps,masks)
            assert 0<=sum(out.values())<=32
            pressure+=sum(out.values())==32
            multi+=1
    for n in (103,104):
        cells={(m,g,rate) for m in MODES for g in GATES for rate in (0,20)}
        cells.update((m,"prefix",rate) for m in ("late","early") for rate in (0,20))
        ordered=config(n,0)["arms"]
        assert len(ordered)==len(cells) and ordered[::-1]==config(n,1)["arms"]
        assert set(ordered)=={f"{m}.{g}.{rate}" for m,g,rate in cells}
    return dict(single=singles,multi=multi,full_width=pressure)


def replay(root):
    raw=root/"wire101_0.json"
    d=json.loads(raw.read_text())
    audit=json.loads((root/"wire101_0_audit.json").read_text())
    assert digest(raw)==audit["sha256"]
    sz=sizes(d)
    incorrect=rejects=checked=0
    for observed,a in zip(d["runs"],audit["samples"],strict=True):
        if observed["policy"] not in MODES:
            continue
        r=observed|dict(gate="prefix")
        x=json.loads(json.dumps(row(d,r,sz)))
        assert all(x[k]==v for k,v in a.items() if k!="arm")
        rejects+=reject_edits(d,r,sz)
        checked+=1
        for gate in ("full","root"):
            wrong=gate=="full" and x["partial_rows"] or gate=="root" and x["partial_drafts"]
            if wrong:
                try:
                    row(d,r|dict(gate=gate),sz)
                except AssertionError:
                    incorrect+=1
                else:
                    raise AssertionError(("inconsistent gate passed",gate))
    assert checked==6 and rejects>0 and incorrect>0
    return dict(sha256=audit["sha256"],prefix_replays=checked,rejected_mutations=rejects,
                rejected_incompatible_labels=incorrect)


if __name__=="__main__":
    print(json.dumps(unit()|replay(Path(sys.argv[1])),indent=2))
