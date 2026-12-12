"""Run on n33 CPU from a directory containing all archived rotation JSON files."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from audit_rotation import audit
from band_opportunity import summarize
from compare_restoration import assess
from summarize_rotation import run


def check():
    counts=Counter()
    ids=set()
    files={}
    for path in sorted(Path(".").glob("rotation[0-9][0-9]*.json")):
        if path.stem.endswith("_audit"):
            continue
        result=audit(path)
        assert result==json.loads(path.with_name(path.stem+"_audit.json").read_text())
        data=json.loads(path.read_text())
        ids.update(data["inputs"])
        counts.update(verified=result["verified"],changes=result["changes"],
                      runs=len(data["runs"]),files=1)
        files[path.name]=dict(sha256=sha256(path.read_bytes()).hexdigest(),
                              outputs=result["verified"],changes=result["changes"],
                              runs=len(data["runs"]),seed=data["seed"],length=data["length"])
    assert all(f"rotation{i:02}.json" in files for i in range(1,14))
    assert "rotation02b.json" in files
    for name,method,lo,hi in (("restoration",assess,8,10),("band_opportunity",summarize,8,10),
                              ("rotation_summary",run,3,11),("donation_summary",run,12,13)):
        summary=method([Path(f"rotation{i:02}.json") for i in range(lo,hi+1)])
        assert summary==json.loads(Path(name+".json").read_text()), name
    return dict(totals=counts,unique_histories=len(ids),files=files)


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
