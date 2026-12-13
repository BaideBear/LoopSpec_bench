"""Cluster-only tests for truncation, disjoint ownership and independent history audit."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import json
import sys

from carry_audit import views,row,reject,sizes
from carry_inputs import STATES,GATES
from carry_policy import prepare,Restore,admission
from eot_policy import admissions
from frontier import Stream,Node,need


def truncation():
    cases=0
    plans=0
    for count in range(1,5):
        for band in combinations(range(4),count):
            p=list(reversed(band))
            for flag in ([False,True] if 0 not in p else [False]):
                d=dict(anchors=list(range(24)),initial=[p[:]]*24,marked=[flag]*24,
                       candidates=[[j+100*i for i in range(len(p))] for j in range(24)])
                for state in STATES:
                    rs=[Stream(j,32,[Node(t,2*b) for t,b in zip(ids,p,strict=True)])
                        for j,ids in enumerate(d["candidates"])]
                    for r in rs:
                        r.stop=flag
                    before=deepcopy(rs)
                    wire=prepare(rs,state)
                    expected=views(d,state)
                    assert ([r.depths() for r in rs],[[x.token for x in r.path] for r in rs],
                        [r.stop for r in rs],[r.depths() for r in wire])==expected
                    assert before[:8]==rs[:8] and all(a is not b for a,b in zip(rs,wire,strict=True))
                    payload=expected[-1]
                    for j in range(8,24):
                        assert payload[j]==p or payload[j]==p[:1] or payload[j]==[0]
                        assert wire[j].path[0].token==rs[j].path[0].token
                        assert wire[j].path[0] is not rs[j].path[0]
                    cases+=1
                    for gate in GATES:
                        for lanes in (1,2,4,8):
                            cache=Restore("blind9",gate,payload)
                            for j in range(lanes-1):
                                cache.retire(j)
                            active=list(range(lanes-1,8))
                            q=list(range(8,24))
                            left=dict.fromkeys(range(24),32)
                            dp=dict(enumerate(expected[0]))
                            arrivals=[0]*24
                            cfg=dict(tick_ms=40.)
                            take=admission("blind9",100,active,dp,left,q,arrivals,cfg,payload=payload)
                            oracle=admissions("blind9",100,active,dict(enumerate(payload)),left,q,arrivals,cfg)
                            assert take==oracle and len(take)==lanes
                            active+=take
                            counts=cache.allocate(active,dp,cache.ready(active,0))
                            jobs=cache.plan(active,dp,left,counts,0,[j for j in active if rs[j].stop])
                            assert len(jobs)==4*lanes and len({i for j,b,i in jobs})==len(jobs)
                            for j in take:
                                assert [b for u,b,i in jobs if u==j]==sum(need(payload[j]),[])
                                assert counts[j]==0
                            plans+=1
    return dict(views=cases,plans=plans)


def replay(root):
    trials=changes=0
    for n in (103,104):
        for o in (0,1):
            tag=f"gate{n}_{o}"
            d=json.loads((root/(tag+".json")).read_text())
            a=json.loads((root/(tag+"_audit.json")).read_text())
            sz=sizes(d)
            for r,prior in zip(d["runs"],a["samples"],strict=True):
                if r["policy"] not in ("exp","delta") or r["rate"]!=20:
                    continue
                r.update(state="all",kept=deepcopy(d["initial"]),kept_ids=deepcopy(d["candidates"]),
                    kept_flags=d["marked"][:],payload=deepcopy(d["initial"]))
                x=row(d,r,sz)
                for k in ("ms","passed","times","rows","graphs","uploads","lost","first95","p95","resident"):
                    assert prior[k]==x[k],k
                changes+=reject(d,r,sz)
                trials+=1
    assert trials==24
    return dict(replayed=trials,edits=changes)


if __name__=="__main__":
    print(json.dumps(truncation()|replay(Path(sys.argv[1])),indent=2))
