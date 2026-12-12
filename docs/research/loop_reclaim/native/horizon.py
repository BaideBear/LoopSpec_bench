"""Matched arrival horizons for the separate extended queue study."""
from itertools import accumulate
from pathlib import Path
import json
import random
import sys



def arrivals(seed,population,initial,duration_ms):
    assert 0<initial<population and duration_ms>0
    rng=random.Random(seed*15881+619)
    waits=list(accumulate(rng.expovariate(1) for j in range(population-initial)))
    return [0]*initial+[max(1,round(t*duration_ms/waits[-1])) for t in waits]


def manifest(root):
    from frontier_bench import history
    from traffic import profile,checkpoints
    seen=set()
    ids=set()
    for i in range(1,29):
        d=json.loads((root/f"traffic{i:02}.json").read_text())
        seen.update(d["inputs"])
        ids.update(d["ids"])
    result={}
    prior=set()
    for seed in (121,122):
        b,origins=history(48,1024,seed)
        b.validate(64)
        fs=b.fingerprints()
        assert len(set(fs))==48 and not seen.intersection(fs)
        seen.update(fs)
        _,work=profile(seed,48,8,2,"fast")
        stops,drop=checkpoints(dict(seed=seed,n=24,initial=8,warm=12,stagger=True,committed=10))
        times={}
        for ms in (6400,5000,4000):
            u=arrivals(seed,48,8,ms)
            assert sorted(u)==u and u[8]>0 and u[-1]==ms
            times[str(ms)]=u
        result[str(seed)]=dict(seed=seed,ids=b.ids,inputs=fs,origins=origins,
            work=work,stops=stops,committed_only=drop,arrivals=times,
            repeated_questions=len(ids.intersection(b.ids)),
            shared_with_previous_seed=len(prior.intersection(b.ids)))
        prior.update(b.ids)
    return result


if __name__=="__main__":
    print(json.dumps(manifest(Path(sys.argv[1])),indent=2))
