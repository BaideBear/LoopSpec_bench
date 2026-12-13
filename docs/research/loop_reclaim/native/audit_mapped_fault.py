"""Independent logical layers and private lane replay for mapped fault fixtures."""
from hashlib import sha256
from pathlib import Path
import json
import sys


def audit(root,stem):
    d=json.loads((root/"traffic82.json").read_text())
    x=json.loads((root/(stem+".json")).read_text())
    assert x["fixture"] and x["status"]=="ok" and x["inputs"]==d["inputs"][:16]
    assert set(x["sources"])=={*d["sources"],"retiring_fault.py","mapped_fault.py"}
    for name,digest in x["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest
        if name in d["sources"]:
            assert digest==d["sources"][name]
    seen=set()
    states=set()
    def successor(p):
        return [p[3],p[0],p[2],p[1]]
    outputs=0
    for r in x["cases"]:
        turns,bad=r["turns"],r["bad"]
        assert (turns,bad) not in seen
        seen.add((turns,bad))
        donor=bad=="outgoing"
        visitor=bad=="incoming"
        lanes=list(range(9))
        layout=[2,34,66,98]
        for _ in range(turns):
            lanes[0],lanes[8]=lanes[8],lanes[0]
            layout=successor(layout)
        assert r["lanes"]==lanes and r["layout"]==layout
        states.add((tuple(layout),lanes[0]))
        assert r["actions"][:2]==[[0,8,"bind"],[0,8,"load"]]
        assert r["actions"][2]==[0,8,"cancel" if donor else "follow"]
        assert r["repairs"]==([[0,0,8]] if donor else [])
        assert r["early"]==int(not donor)
        assert r["path"][:2]==[[3,2],[0] if donor else [3]]
        if donor:
            assert r["path"][:5]==[[3,2],[0],[1],[2],[3]]
        if visitor:
            assert r["path"][2]==[0]
        assert r["final"]==[8,*range(1,8)]
        lanes[0],lanes[8]=lanes[8],lanes[0]
        assert r["private"]==lanes and r["after"]==successor(layout)
        assert r["seen"]==[[0,0 if donor else 8,34 if donor else 98,layout[1],346030080,346030080]]
        assert len(r["tokens"])==9
        for j,seq in enumerate(r["tokens"]):
            n=len(d["base"][j])
            size=6 if j else 2
            assert seq==d["reference"][j][:n+size] and len(seq)==n+size
            if j in (0,8):
                assert (seq[n]!=r["guesses"][j//8])==(donor if not j else visitor)
            outputs+=size
    assert seen=={(n,k) for n in (0,2,3,4,5,7) for k in ("none","outgoing","incoming")}
    assert len(states)==6
    return dict(cases=len(seen),layouts=len(states),repairs=sum(b=="outgoing" for _,b in seen),
                visitor_rejections=sum(b=="incoming" for _,b in seen),outputs=outputs)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2]),indent=2))
