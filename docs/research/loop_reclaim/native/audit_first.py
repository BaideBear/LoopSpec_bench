"""Classify first-prediction revisions offline, never inside the scheduler."""
import json
from pathlib import Path
import sys
from audit_prompt import audit
from document_prior import proposal


def check(path):
    d=json.loads(path.read_text())
    a=audit(path)
    cal=proposal(d["workload"],d["samples"],d["model"])
    assert json.loads(json.dumps(cal))==d["calibration"]
    guesses=cal["guesses"]
    answers=[v[0] for v in d["reference"]]
    correct=sum(x==y for x,y in zip(guesses,answers,strict=True))
    table={}
    for pattern,arms in a["table"].items():
        table[pattern]={}
        for name,arm in arms.items():
            runs=[r for r in d["runs"] if (r["pattern"],r["name"])==(pattern,name)]
            counts=[]
            for r in runs:
                both=sum(t[0]==t[1] for t in r["emitted_ms"])
                first={}
                for event in r.get("disagreements",[]):
                    i=event["rid"]
                    if event["original"]:
                        first.setdefault(i,event)
                helpful=sum(v["new"]==answers[i] for i,v in first.items())
                harmful=sum(v["old"]==answers[i] for i,v in first.items())
                assert helpful+harmful<=len(first)
                detail=None
                if "disagreements" in r:
                    detail=dict(first_disagreements=len(first),correct_to_wrong=harmful,
                            wrong_to_correct=helpful,wrong_to_wrong=len(first)-helpful-harmful)
                counts.append(dict(together=both,discarded=r["discarded_finals"],
                    first_review=detail,reclaims=r["prefill_traces"].get("reclaimed",0)))
            row=dict(counts=counts)
            for key in ("prior","prior_protected","guarded","prior_extend"):
                if key not in arms or key==name:
                    continue
                row[key]={field:round(100*(1-arm[field]/arms[key][field]),2)
                          for field in ("ttft","second","fourth","completion","ms")}
            table[pattern][name]=row
    return dict(matched=a["matched"],hits=correct,table=table)


if __name__=="__main__":
    print(json.dumps({p.stem:check(p) for p in map(Path,sys.argv[1:])},indent=2))
