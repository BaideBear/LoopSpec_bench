"""Reject changed bytes, stage addresses, GPU ordering and false delivery times."""
from copy import deepcopy
from pathlib import Path
import json
import sys

from audit_gate import split_run


def test(d):
    count=0
    def changed(r,edit):
        nonlocal count
        z=deepcopy(r)
        edit(z)
        try:
            split_run(d,z)
        except AssertionError:
            count+=1
        else:
            raise AssertionError("altered evidence was accepted")
    for r in d["runs"]:
        if r["gate_checks"]:
            changed(r,lambda z:z["gate_checks"][0].__setitem__(3,not z["gate_checks"][0][3]))
            changed(r,lambda z:z["gate_checks"][0].__setitem__(2,2))
            changed(r,lambda z:z["gate_checks"][0].__setitem__(4,-100))
            changed(r,lambda z:z["gate_checks"].append(z["gate_checks"][0]))
        if r["avoided"]:
            changed(r,lambda z:z["avoided"][0].__setitem__(3,[15]*8))
        if not r["consumed"]:
            continue
        split_run(d,r)
        index=r["consumed"][0][0]
        changed(r,lambda z:z["waves"][index][4][0].__setitem__(1,-1))
        changed(r,lambda z:z["waves"][index].__setitem__(2,7))
        changed(r,lambda z:z["waves"][index].__setitem__(5,1))
        changed(r,lambda z:z["consumed"][0].__setitem__(4,-1))
        changed(r,lambda z:z["tokens"][0].__setitem__(-1,-1))
        changed(r,lambda z:z["times"][0].__setitem__(0,0))
        changed(r,lambda z:z["transfers"][0].__setitem__(6,-1))
        changed(r,lambda z:z["bands"][0].__setitem__(1,4))
    assert count>=8
    print("Rejected changed records",count)


if __name__=="__main__":
    test(json.loads(Path(sys.argv[1]).read_text()))
