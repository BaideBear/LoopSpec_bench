"""Try corrupting real n33 records, one field at a time."""
from copy import deepcopy
from pathlib import Path
import json
import sys
from audit_booking import run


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
        if r.get("plans"):
            for key in ("job","count","finish","opening","before","after"):
                fail(lambda z:z["plans"][0].update({key:-2}))
            fail(lambda z:z["plans"].pop())
        if r["bands"]:
            fail(lambda z:z["bands"][0].__setitem__(1,5))
            fail(lambda z:z["bands"][0].__setitem__(3,0))
        for i,(ids,pred) in enumerate(r["observations"]):
            if ids:
                fail(lambda z:z["observations"][i][0].append(4))
                break
    print("Rejected altered records",total)


if __name__=="__main__":
    test(json.loads(Path(sys.argv[1]).read_text()))
