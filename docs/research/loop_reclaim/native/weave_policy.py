"""New chat histories. Freeze the host representation at the suspension boundary."""
from pathlib import Path
import json
import random
import sys

import eot_inputs as chats


PLAN={97:(154,40,8),98:(155,48,16),99:(156,64,16)}
MODES=("kv","all","low","high","early","late","retry","shuffle","stripe")
BYTES=32*1024*21120


def cfg_for(n,rate):
    seed,offset,size=PLAN[n]
    assert rate in (0,20,32)
    rng=random.Random(seed*113+989)
    steps=[0,1,2,3]*(3*size//4)
    rng.shuffle(steps)
    shift={97:0,98:3,99:6}[n]
    arms=list(MODES[shift:]+MODES[:shift])
    if n==97:
        # Development only. Two rates, reverse order in the second round.
        assert rate==20
        arms=[f"{a}.{(20,0)[(i+k)%2]}" for k in range(2) for i,a in enumerate(arms)]
    else:
        arms=[f"{a}.{rate}" for a in arms]
    return dict(n=3*size,initial=8,seed=seed,max_tokens=32,length=1024,warm=steps,
                tick_ms=40.,guard_ms=1250,arms=arms,repeats=2,horizon_ms=800 if n==97 else 2500,
                cap=8,backed=True,rate=rate)


def choose(mode,paths,seed):
    # One cohort has already paused. Do not access answers, timestamps or future corrections.
    assert mode in MODES and len(paths)==8
    result=[]
    for i,p in enumerate(paths):
        assert list(p)==sorted(set(p),reverse=True) and 0<=min(p)<=max(p)<4
        root=p[0]
        # Earliest possible use with and without a wrong edge. Greedy
        # advancement consumes only a prefix. A correction may request
        # zero immediately after the current graph.
        if mode=="kv" or (mode=="stripe" and i%2):
            bands=[]
        elif mode in ("all","stripe"):
            bands=[0,1,2,3]
        elif mode=="low":
            bands=[0,1]
        elif mode=="high":
            bands=[2,3]
        else:
            # Compress the next reads to get them through a bandwidth
            # bottleneck first. The opposite choice avoids projection
            # on the immediate causal path when compute is saturated.
            second=p[1] if len(p)>1 else (root+1)%4
            early={root,second}
            if mode=="late":
                bands=set(range(4))-early
            elif mode=="early":
                bands=early
            else:
                bands={root,0 if root else 1}
        result.append(sorted(bands))
    if mode=="shuffle":
        # A blinded negative control. Permute within the saved cohort,
        # preserving the exact histogram of all four physical depths.
        random.Random(seed+705).shuffle(result)
    return result


def masks(mode,initial,seed):
    assert len(initial)%8==0
    return [[] for _ in range(8)]+[bits for i in range(8,len(initial),8)
            for bits in choose(mode,initial[i:i+8],seed+i)]


def batch(n):
    chats.PLAN[n]=PLAN[n]
    return chats.inputs(n)


def manifest(root):
    chats.PLAN.update(PLAN)
    d=chats.manifest(root)
    previous=json.loads((root/"eot_inputs.json").read_text())
    assert all(d["batches"][int(k)]==v for k,v in previous["batches"].items())
    d["batches"]={n:d["batches"][n] for n in PLAN}
    return d


if __name__=="__main__":
    print(json.dumps(manifest(Path(sys.argv[1])),indent=2))
