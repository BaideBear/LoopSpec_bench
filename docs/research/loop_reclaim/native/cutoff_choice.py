"""On observed choices, change only the information used for the next action."""
from collections import Counter
import json
from pathlib import Path
import sys
from cutoff_policy import Dispatch,Job
from cutoff_inputs import ARMS
from cutoff_audit import trace,sizes
from eot_inputs import digest


def examine(d,r,sz):
    trace(d,r,sz)
    rate=r["rate"]
    n=0
    costs={j:{b:s for u,b,i,t,s in r["offers"] if u==j} for j in range(8,24)}
    shadow={p:Dispatch(p,rate,d["cfg"]["tick_ms"]) for p in ARMS}
    changes={p:[] for p in ARMS}
    competition=0
    for i,((decision,offered,index),issue) in enumerate(zip(r["choices"],r["transfers"],strict=True)):
        while n<offered:
            j,b,slot,at,size=r["offers"][n]
            for q in shadow.values():
                if b==-1:
                    q.admit(j,d["initial"][j],d["arrivals"][j],costs[j])
                q.accept(Job(j,b,slot,size))
            n+=1
        active=shadow["fifo"].queue
        # Count unique eligible heads without consulting any deadlines.
        users,slots=set(),set()
        possible=0
        for x in active:
            if x.user not in users and x.address not in slots:
                possible+=1
            users.add(x.user)
            slots.add(x.address)
        competition+=possible>1
        for policy,q in shadow.items():
            old=q.queue.copy()
            proposal,k=q.pop(decision-r["epoch"])
            executed=old.pop(index)
            assert [executed.user,executed.band,executed.slot,executed.size]==issue[:4]
            if k!=index:
                assert possible>1 and proposal.user!=executed.user
                changes[policy].append([i,*executed.key,*proposal.key])
            # Rejoin the observed state for the next comparison. No
            # assumed service time, counterfactual admission, or SLO.
            q.queue=old
    assert n==80 and all(not q.queue for q in shadow.values()) and not changes["depth_pack"]
    return dict(competition=competition,changes=changes)


def collect(root):
    results={}
    for n in (105,106):
        for o in (0,1):
            tag=f"cutoff{n}_{o}"
            f=root/(tag+".json")
            d=json.loads(f.read_text())
            a=json.loads((root/(tag+"_audit.json")).read_text())
            assert d["status"]=="ok" and digest(f)==a["sha256"]
            sz=sizes(d)
            for r in d["runs"]:
                if r["dispatch"]!="depth_pack":
                    continue
                key=f'{r["policy"]}.{r["rate"]}'
                results.setdefault(key,{})[tag]=examine(d,r,sz)
    assert len(results)==4 and all(len(x)==4 for x in results.values())
    return results


def table(results):
    print("# 固定每次决策的现场，换策略会不会换人\n")
    print("每行只看整链调度的四轮实测，共 320 次发起。表中统计可选人数至少两人的决策数和只看根时改变的次数。")
    print("分次依次为 105 正反序、106 正反序。每次比较后回到真实选择，不累计虚拟动作，不计算反事实速度。\n")
    print("| 格式和限额 | 有竞争 | 只看根改选 | 分次改选 | 无深度改选 | 按单笔期限改选 | 按到达改选 | FIFO 改选 |")
    print("|---|---:|---:|---|---:|---:|---:|---:|")
    for key in sorted(results):
        seq=list(results[key].values())
        count=sum(x["competition"] for x in seq)
        totals=Counter()
        for x in seq:
            totals.update({k:len(v) for k,v in x["changes"].items()})
        by=" / ".join(str(len(x["changes"]["root_pack"])) for x in seq)
        print(f'| {key} | {count} | {totals["root_pack"]} | {by} | {totals["flat_pack"]} | '
              f'{totals["depth"]} | {totals["arrival"]} | {totals["fifo"]} |')


if __name__=="__main__":
    out=collect(Path(sys.argv[1]))
    if "--table" in sys.argv:
        table(out)
    else:
        print(json.dumps(out,separators=(",",":")))
