"""Verify that each 1536-token history preserves the short input as an exact suffix."""
import json
from pathlib import Path
from frontier_bench import history


def verify(root):
    result={}
    for i in (21,22):
        x=json.loads((root/f"traffic{i}.json").read_text())
        seed=x["cfg"]["seed"]
        a,aa=history(24,768,seed)
        b,bb=history(24,1536,seed)
        assert x["inputs"]==a.fingerprints() and x["origins"]==aa
        assert a.ids==b.ids==x["ids"] and a.suffixes==b.suffixes
        assert all(doc[-768:]==tail for doc,tail in zip(b.docs,a.docs,strict=True))
        assert all(o[-len(p):]==p for p,o in zip(aa,bb,strict=True))
        result[f"traffic{i+2}"]=dict(original=i,seed=seed,ids=b.ids,inputs=b.fingerprints(),
                                     origins=bb,matched_suffix=768)
    return result


if __name__=="__main__":
    import sys
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
