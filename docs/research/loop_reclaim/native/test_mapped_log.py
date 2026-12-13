"""Try corrupting real n33 records, one field at a time."""
from copy import deepcopy
from pathlib import Path
import json
import sys
from audit_mapped import run


def test(d):
    total=0
    for r in d["runs"]:
        run(d,r)
        def fail(change):
            nonlocal total
            z=deepcopy(r)
            change(z)
            try:
                run(d,z)
            except AssertionError:
                total+=1
            else:
                raise AssertionError(("tampering accepted",r["arm"],change))
        fail(lambda z:z["tokens"][0].__setitem__(-1,-1))
        fail(lambda z:z["times"][0].__setitem__(0,-1))
        fail(lambda z:z["transfers"][0].__setitem__(6,-1))
        fail(lambda z:z["rows"].update(head=0))
        fail(lambda z:z["observations"][-1][1].__setitem__(-1,-1))
        fail(lambda z:z["lanes"].__setitem__(0,-1))
        fail(lambda z:z["layouts"][2].__setitem__(1,-1))
        if r["maps"]:
            fail(lambda z:z["maps"][0][-1].__setitem__(3,-1))
        if r["ahead"]:
            fail(lambda z:z["ahead"][0].__setitem__(4,0))
            fail(lambda z:z["ahead"][0].__setitem__(5,-1))
        if r["prefetch"]:
            fail(lambda z:z["prefetch"][0].__setitem__(1,0))
            fail(lambda z:z["prefetch"][0].__setitem__(2,-1))
        if r["d2d"]:
            fail(lambda z:z["d2d"][0].__setitem__(2,0))
        if r["arm"]!="slots":
            for event,(_,ops,*_) in enumerate(r["events"]):
                if any(op=="bind" for i,j,op in ops):
                    fail(lambda z:z["events"][event].__setitem__(1,[]))
                    break
        for i,(ids,pred) in enumerate(r["observations"]):
            if ids:
                fail(lambda z:z["observations"][i][0].append(4))
                break
    print("Rejected altered records",total)


if __name__=="__main__":
    test(json.loads(Path(sys.argv[1]).read_text()))
