"""Reserve new native Huginn histories independently of timing outcomes."""
import json
from pathlib import Path
import sys
import eot_inputs as chats


def batch(n):
    assert n in (100,101,102)
    chats.PLAN[n]={100:(157,80,1),101:(158,81,8),102:(159,89,8)}[n]
    return chats.inputs(n)[0]


def verify(root):
    used=set()
    queries=set()
    for template,ids in (("traffic{:02}.json",range(1,94)),("eot{}.json",[94,95,96]),
                         ("weave{}.json",[97,98,99]),("sweep{:02}.json",[1,2])):
        for i in ids:
            data=json.loads((root/template.format(i)).read_text())
            used.update(data["inputs"])
            queries.update(data["ids"])
    prior=set()
    out={}
    for n in (100,101,102):
        b=batch(n)
        fp=b.fingerprints()
        assert len(set(fp))==len(fp) and used.isdisjoint(fp)
        assert prior.isdisjoint(b.ids)
        out[n]=dict(ids=b.ids,fp=fp,old_questions=len(queries.intersection(b.ids)))
        used.update(fp)
        prior.update(b.ids)
    return out


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
