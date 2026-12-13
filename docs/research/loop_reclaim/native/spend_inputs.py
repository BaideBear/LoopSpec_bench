"""Check history disjointness, including earlier microbenchmarks, before measurement."""
from pathlib import Path
import json
import sys
from frontier_bench import history
from spend_policy import BATCH as SCHEDULE


def check(root):
    known=set()
    ids=set()
    for stem in ("sweep01","sweep02",*(f"traffic{i:02}" for i in range(1,91))):
        d=json.loads((root/(stem+".json")).read_text())
        known.update(d["inputs"])
        ids.update(d["ids"])
    assert len(known)==1376
    plan={}
    for n,(seed,offset) in SCHEDULE.items():
        batch,origins=history(48,1024,seed)
        batch.validate(64)
        f=batch.fingerprints()
        assert len(set(f))==48
        if n==91:
            assert f==json.loads((root/"traffic90.json").read_text())["inputs"]
        else:
            assert known.isdisjoint(f)
        plan[n]=dict(seed=seed,offset=offset,inputs=f,ids=batch.ids,origins=origins,
                     old_ids=len(set(batch.ids)&ids))
        known.update(f)
        ids.update(batch.ids)
    return plan


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
