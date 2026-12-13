"""Reserve two further sets of complete 1024-token prompts, including the query IDs."""
import json
from pathlib import Path
import sys

import eot_inputs as chats
from gate_policy import BATCHES,config
from horizon import arrivals


def batch(n):
    chats.PLAN[n]=BATCHES[n]
    return chats.inputs(n)[0]


def manifest(root):
    used=set()
    seen=set()
    old=json.loads((root/"wire_inputs.json").read_text())
    for row in old.values():
        used.update(row["fp"])
        seen.update(row["ids"])
    for template,ids in (("traffic{:02}.json",range(1,94)),("eot{}.json",[94,95,96]),
                         ("weave{}.json",[97,98,99]),("sweep{:02}.json",[1,2])):
        for i in ids:
            data=json.loads((root/template.format(i)).read_text())
            used.update(data["inputs"])
            seen.update(data["ids"])
    prior=set().union(*(row["ids"] for row in old.values()))
    out={}
    for n in BATCHES:
        b=batch(n)
        fp=b.fingerprints()
        assert len(set(fp))==len(set(b.ids))==24 and used.isdisjoint(fp)
        assert prior.isdisjoint(b.ids)
        c=config(n,0)
        assert config(n,1)["arms"]==c["arms"][::-1]
        out[n]=dict(ids=b.ids,fp=fp,seed=c["seed"],old_questions=len(seen.intersection(b.ids)),
                    warm=c["warm"],arrivals=arrivals(c["seed"],24,8,1050),arms=c["arms"])
        prior.update(b.ids)
        used.update(fp)
    return out


if __name__=="__main__":
    print(json.dumps(manifest(Path(sys.argv[1])),indent=2))
