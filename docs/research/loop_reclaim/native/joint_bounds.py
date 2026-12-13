"""Conditional timing bounds for a request left in the final band during readmission."""
from collections import Counter
from pathlib import Path
import json
import sys
from audit_band import audit
from continuation_report import metric
from joint_report import trace


def explain(d,r,s):
    data=trace(d,r,s)
    events=r["events"]
    full={j:now for now,ops,*_ in events for _,j,kind in ops if kind in ("resume","promote","enter")}
    assert len(full)==len(d["arrivals"])-8
    cases=[]
    for event in data["witnesses"]:
        j=event["root"]
        at=d["arrivals"][j]
        due=at+500
        first,second=r["times"][j][:2]
        step=next(t for t,e in enumerate(events) if e[-1]==event["end"])
        # On this recorded schedule no result could be visible before this
        # next graph finishes. A modified scheduler could change its time.
        next_graph=next(e[-1] for e in events[step+1:] if e[5])
        assert at<=first==event["end"]<=next_graph<=second and first<=full[j]<=second
        m=metric(r["times"][j],at)
        cases.append(dict(id=j,rep=r["rep"],returning=event["returns"],arrival=at,first=first,second=second,
                          due=due,full=full[j],next_graph=next_graph,passed=m["passed"],
                          late_second=m["late12"],no_slot_in_time=int(full[j]>due),
                          next_graph_late=int(next_graph>due),slack=due-first,
                          lower_delivery=second-750,latest_delivery=due,
                          feasible_window=int(max(first,second-750)<=due)))
    return cases


def summarize(items):
    counts=Counter()
    for c in items:
        counts.update(roots=1,met=c["passed"],late_second=c["late_second"],
                      met_after_deadline_slot=c["passed"]*c["no_slot_in_time"],
                      met_need_current_graph=c["passed"]*c["next_graph_late"],
                      late_with_retiming_window=c["late_second"]*c["feasible_window"])
    return dict(counts)


def report(root):
    out={}
    for group,nums in (("selected",[53,54]),("unfiltered",[55,56])):
        cases=[]
        batches={}
        for n in nums:
            path=root/f"traffic{n}.json"
            d=json.loads(path.read_bytes())
            a=audit(path)
            assert a==json.loads((root/f"traffic{n}_audit.json").read_text())
            records=[entry for r in d["runs"] if r["arm"]=="joint_fifo"
                     for entry in explain(d,r,a["arms"][r["arm"]][r["rep"]])]
            cases.extend(records)
            batches[str(n)]=dict(summary=summarize(records),events=records)
        distinct={(k,c["id"]) for k,b in batches.items() for c in b["events"]}
        out[group]=dict(summary=summarize(cases),distinct_roots=len(distinct),batches=batches)
    return out


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1])),indent=2))
