"""Conditional SLO and slot witnesses. Hold the recorded graph opportunities fixed."""
import json
from pathlib import Path
import sys

from gate_value import analyze,best
from gate_policy import GATES


def evaluate(d,r,gate):
    # Do not constrain alternatives by observed exit times. Keep scheduling
    # at all later real graphs, granting all pages after the actual exit.
    end_times=[[] for _ in range(24)]
    init=d["initial"]
    depth=[(p+[0]*32)[:32] for p in init]
    length=list(map(len,d["reference"]))
    admitted=set(range(8))
    tickets=[]
    peak=graph=0
    excess=None
    first_steps={j:[] for j in range(8,24)}
    for start,new,done,moves,rows,end,marked in r["events"]:
        admitted.update(new)
        residents=sorted(j for j in admitted if len(end_times[j])<length[j])
        peak=max(peak,len(residents))
        if len(residents)>9 and excess is None:
            excess=dict(at=start,at_least=residents,new=new)
        assert done<=len(tickets)
        tickets.extend(moves)
        if not any(k for j,l,p,k in rows):
            continue
        graph+=1
        active={j:(p,k) for j,l,p,k in rows}
        for j in residents:
            mask=15
            if j>=8 and j in active:
                mask=sum(1<<b for user,b,_ in tickets[:done] if user==j)
            old=depth[j]
            nxt=best(old,mask,gate)
            if j>=8 and len(end_times[j])<min(2,length[j]):
                p,k=active.get(j,([],0))
                first_steps[j].append(dict(graph=graph,start=start-d["arrivals"][j],
                    end=end-d["arrivals"][j],mask=mask,real=p[:k],after=nxt[:2]))
            for i in range(length[j]):
                if old[i]<4 and nxt[i]==4:
                    assert len(end_times[j])==i
                    end_times[j].append(end)
            depth[j]=nxt
    assert len(tickets)==64 and len(admitted)==24
    observed=[]
    forced=[]
    witnesses=[]
    late_exit=[]
    for j,ts in enumerate(r["times"]):
        end=end_times[j]
        a=d["arrivals"][j]
        if gate==r.get("gate","prefix"):
            assert len(end)==len(ts) and all(x<=y for x,y in zip(end,ts))
        if j<8:
            continue
        if len(end)<len(ts) or end[-1]>ts[-1]:
            late_exit.append(j)
        due=[a+500+100*i for i in range(len(ts))]
        actual=all(t<=u for t,u in zip(ts,due))
        if actual:
            observed.append(j)
        for i,u in enumerate(due):
            # Outside the observation window no claim is made if the
            # optimistic stream still needs unobserved future opportunities.
            if i<len(end) and end[i]<=u or i>=len(end) and u>r["ms"]:
                continue
            forced.append(j)
            if actual:
                witnesses.append(dict(user=j,position=i,actual=ts[i]-a,deadline=u-a,
                    earliest=end[i]-a if i<len(end) else None,observed_until=r["ms"]-a,
                    initial=init[j],first_two=first_steps[j]))
            break
    if gate==r.get("gate","prefix"):
        assert peak<=9 and not witnesses and not late_exit
    return dict(observed_hits=observed,impossible=forced,lost_from_hits=witnesses,
                cannot_retire_by_original_end=late_exit,required_slots=peak,excess=excess)


def report(root,tag):
    proof=analyze(root,tag)
    d=json.loads((root/(tag+".json")).read_text())
    out=[]
    for item in proof["values"]:
        r,=[q for q in d["runs"] if q["rate"]==item["rate"] and q["policy"]==item["mode"]
             and q.get("gate","prefix")==item["gate"]]
        tests={g:evaluate(d,r,g) for g in GATES}
        assert set(tests["prefix"]["impossible"])<=set(tests["root"]["impossible"])<=set(tests["full"]["impossible"])
        for g in GATES:
            assert len(tests[g]["cannot_retire_by_original_end"])<=item["summary"][g]["users"]
        out.append(dict(mode=item["mode"],gate=item["gate"],rate=item["rate"],tests=tests))
    return dict(tag=tag,sha256=proof["sha256"],values=out)


def table(reports):
    print("# 固定图步、准入和可见就绪信号后，哪些达标请求必然失约\n")
    print("每个单元格描述一种更换执行条件的推算，没有计入新的 GPU 测量。")
    print("新增失约只统计 16 位新到用户中原本全程达标的子集。槽位下界包括在场用户。")
    for d in reports:
        print("\n## "+d["tag"]+"\n")
        print("| 限额 | 格式 | 原条件 | 原达标 | 计算条件 | 必然失约 | 其中新增失约用户 | 无法按原时刻离场 | 所需槽位下界 |")
        print("|---|---|---|---:|---|---:|---|---:|---:|")
        for r in sorted(d["values"],key=lambda x:(-x["rate"],x["mode"],x["gate"])):
            for g in ("full","root","prefix"):
                v=r["tests"][g]
                lost=", ".join(str(t["user"]) for t in v["lost_from_hits"]) or "—"
                print(f'| {r["rate"] or "不限"} | {r["mode"]} | {r["gate"]} | {len(v["observed_hits"])} | '
                      f'{g} | {len(v["impossible"])} | {lost} | {len(v["cannot_retire_by_original_end"])} | '
                      f'{v["required_slots"]} |')


if __name__=="__main__":
    reports=[report(Path(sys.argv[1]),arg) for arg in sys.argv[2:] if arg!="--table"]
    assert reports
    if "--table" in sys.argv:
        table(reports)
    else:
        print(json.dumps(reports,indent=2))
