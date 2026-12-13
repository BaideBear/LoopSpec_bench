"""Reject mutations of admitted users, ownership, readouts, and transfer clocks."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys

from audit_pool import run


@contextmanager
def change(v,k,replacement):
    old=v[k]
    assert old!=replacement
    v[k]=replacement
    try:
        yield
    finally:
        v[k]=old


def cases(r):
    for k in ("checked","match"):
        yield r,k,False
    enter=next(row for row in r["events"] if row[1])
    yield enter[1],0,0
    yield enter,2,100000
    load=next(row[3][0] for row in r["events"] if row[3])
    yield load,2,(load[2]+1)%36
    first=r["events"][0]
    yield first[4][0],1,9
    yield first[4][0][2],0,4
    yield first[4][0],3,0
    yield r["transfers"][0],1,4
    yield r["transfers"][1],2,36
    yield r["transfers"][1],3,0
    yield r["transfers"][1],5,r["ms"]+20
    yield r["tokens"][0],-1,-9
    yield r["times"][8],0,-10.
    stamp=0
    found=False
    for t,ops,done,loads,rows,end in r["events"]:
        pos=0
        for j,i,p,k in rows:
            if k and p[0]==3:
                yield r["preds"][stamp],pos,-8
                found=True
                break
            pos+=k
        if found:
            break
        stamp+=int(pos>0)
    assert found
    yield r,"reloads",r["reloads"]+1
    yield r["packs"],"core",1
    if r["drops"]:
        yield r["drops"][0],1,-3


if __name__=="__main__":
    d=json.loads(Path(sys.argv[1]).read_text())
    count=0
    for r in d["runs"]:
        run(d,r)
        for v,key,replacement in cases(r):
            with change(v,key,replacement):
                try:
                    run(d,r)
                except AssertionError:
                    count+=1
                else:
                    raise ValueError((r["arm"],count,key,replacement))
    print("Rejected edited records",count)
