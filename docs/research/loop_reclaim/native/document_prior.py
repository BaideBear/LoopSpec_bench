"""A first-token mode from older, disjoint requests, with no model calls.

The lookup assumes the prompt family is known from the serving endpoint.
Never update a table with queries in the timed workload.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json


def proposal(workload, ids, model, folder=Path(__file__).parent):
    if workload=="mixed":
        # Earlier sheets. The three test documents must not overlap in source questions.
        sources=["joint02","joint03","joint04"]
        key=lambda rid:"sheet"
    elif workload in ("private","cold"):
        sources=["layout02"]
        key=lambda rid:rid.split(":")[0]
    else:
        raise ValueError("no disjoint calibration for this layout")
    counters=defaultdict(Counter)
    digests={}
    seen=set()
    for tag in sources:
        raw=(folder/(tag+".json")).read_bytes()
        digests[tag]=hashlib.sha256(raw).hexdigest()
        d=json.loads(raw)
        assert d["status"]=="ok" and d["model"]==model
        for rid,token in zip(d["samples"],d["seeds"],strict=True):
            assert rid not in seen and rid not in ids, "calibration overlaps evaluation"
            seen.add(rid)
            counters[key(rid)][token]+=1
    if workload=="mixed":
        docs={f"gsm8k:{base+i}" for base in [int(r.split(":")[1]) for r in ids[:3]]
                                  for i in range(12)}
        assert not docs.intersection(seen)
    modes={k:min(freq,key=lambda token:(-freq[token],token)) for k,freq in counters.items()}
    return dict(guesses=[modes[key(rid)] for rid in ids],counts=dict(counters),sha256=digests)
