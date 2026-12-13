"""Verify recorded fault fixtures against the original R32 reference."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def audit(root,stem):
    d=json.loads((root/"traffic81.json").read_text())
    trial=json.loads((root/(stem+".json")).read_text())
    assert trial["fixture"] and trial["status"]=="ok" and trial["inputs"]==d["inputs"][:16]
    assert set(trial["sources"])=={*d["sources"],"retiring_fault.py"}
    for name,digest in trial["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest
        if name in d["sources"]:
            assert digest==d["sources"][name]
    seen=set()
    count=0
    for x in trial["cases"]:
        a,wrong,inspect=x["donor"],x["wrong"],x["inspect"]
        assert (a,wrong,inspect) not in seen
        seen.add((a,wrong,inspect))
        assert x["actions"][:2]==[[a,8,"bind"],[a,8,"load"]]
        assert x["repairs"]==([[a,a,8]] if wrong else [])
        assert x["depth"]==([[3,2],[0],[1],[2],[3]] if wrong else [[3,2],[3]])
        assert x["early"]==int(not wrong)
        assert x["actions"][2]==[a,8,"cancel" if wrong else "admit"]
        assert len(x["tokens"])==9
        for j,seq in enumerate(x["tokens"]):
            c=len(d["base"][j])
            n=2 if j==a else 6
            assert seq==d["reference"][j][:c+n] and len(seq)==c+n
            if j==a:
                assert wrong==(x["guess"]!=seq[c])
            count+=n
        guest=[a,8,98,32*1024*10560,32*1024*10560]
        restored=[a,a,34,32*1024*10560,32*1024*10560]
        assert x["seen"].count(restored)==int(wrong)
        assert x["seen"].count(guest)==int(inspect)*sum(op=="load" for _,_,op in x["actions"])
        assert all(row in (guest,restored) for row in x["seen"])
    assert seen=={(a,x,y) for a in (0,3,6) for x,y in ((False,True),(True,True),(True,False))}
    return dict(cases=len(seen),repairs=sum(x for a,x,y in seen),outputs=count)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2]),indent=2))
