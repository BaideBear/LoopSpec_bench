"""Audit speculative row lifetimes and necessary dependencies at measured graph boundaries.

No timing simulator. This uses only executed native graph opportunities and
the ready flags actually observed at each selection, including zero-width users.
"""
from collections import Counter
from itertools import product,combinations
from pathlib import Path
import sys
import json

from audit_eot import change_chain
from eot_inputs import digest
from gate_policy import GATES,MODES
from gate_audit import row as check_gate
from wire_live_audit import sizes,audit_row


def best(depth,mask,gate):
    # A position at depth b can run one more band only if the preceding
    # position has already finished that band. Relax finite batch size,
    # proposal errors, and the contiguous-prefix rule. Credit even rejected
    # initial proposals optimistically. No use of future readiness.
    nxt=depth[:]
    for i,b in enumerate(depth):
        if b==4 or not mask>>b&1:
            continue
        prev=4 if i==0 else depth[i-1]
        if mask<15 and (gate=="full" or (gate=="root" and prev<4)):
            continue
        if prev>b:
            nxt[i]+=1
    return nxt


def unit():
    # One-step dominance, INCLUDING arbitrary suffix rejections. Induction
    # gives the same bound for any fixed sequence of readiness masks.
    states=[list(v)+(4-len(v))*[0] for n in range(1,5)
            for v in combinations(range(3,-1,-1),n)]
    tests=0
    for p in states:
        for mask,gate in product(range(16),GATES):
            top=best(p,mask,gate)
            for n in range(5):
                if n and any(not mask>>v&1 for v in p[:n]):
                    continue
                if n>1 and any(x<=y for x,y in zip(p,p[1:n])):
                    continue
                if mask<15 and (gate=="full" and n or gate=="root" and n>1):
                    continue
                for cut in range(1,5):
                    after=[(v+(i<n)) if i<cut else 0 for i,v in enumerate(p)]
                    assert all(a<=b for a,b in zip(after,top))
                    tests+=1
    monotone=0
    for g,m in product(GATES,range(16)):
        for x,y in product(range(5),repeat=2):
            for X,Y in product(range(x,5),range(y,5)):
                low=best([x,y],m,g)
                high=best([X,Y],m,g)
                assert low[1]<=high[1]
                monotone+=1
    print("One-step prefix / rejection cases",tests,"pairwise monotonicity",monotone)


def trace(d,r):
    # Track each executed eight-loop row by node identity through correction.
    # A new zero-depth node has no history, even if its token text recurs.
    tokens=[t[:] for t in d["candidates"]]
    paths=[p[:] for p in d["initial"]]
    marked=d["marked"][:]
    done=[0]*24
    nodes=[[["saved"]*b for b in p] for p in paths]
    optimistic=[{g:(p+[0]*32)[:32] for g in GATES} for p in paths]
    ledgers=[Counter() for _ in paths]
    consumed=iter(r["preds"])
    tickets=[]
    witness=[{} for _ in paths]
    rows=0
    graph=0
    for now,entrant,seen,moves,actual,end,flags in r["events"]:
        assert seen<=len(tickets)
        tickets.extend(moves)
        if not any(k for j,l,p,k in actual):
            continue
        graph+=1
        preds=iter(next(consumed))
        for j,l,p,k in actual:
            assert paths[j]==p and list(map(len,nodes[j]))==p
            assert marked[j]==(j in flags)
            mask=15 if j<8 else sum(1<<b for who,b,slot in tickets[:seen] if who==j)
            assert all(mask>>b&1 for b in p[:k])
            for g in GATES:
                optimistic[j][g]=best(optimistic[j][g],mask,g)
            if k==0:
                continue
            ys=[next(preds) for _ in range(k)]
            q,z,flag,out,waste,reject=change_chain(tokens[j],p,marked[j],ys,done[j],32)
            ledger=ledgers[j]
            for i in range(k):
                name=("full" if mask==15 else "partial")+("_root" if not i else "_draft")
                nodes[j][i].append(name)
                ledger["run_"+name]+=1
            rows+=k
            assert len(out)<=1
            if out:
                assert out==d["reference"][j][done[j]:done[j]+1]
                assert len(nodes[j][0])==4 and end==r["times"][j][done[j]]
                for name in nodes[j][0]:
                    ledger["use_"+name]+=1
                for g in GATES:
                    if optimistic[j][g][done[j]]<4:
                        ledger["behind_"+g]+=1
                        witness[j].setdefault(g,dict(index=done[j],end_ms=end,graph=graph,
                                            max_bands=optimistic[j][g][done[j]]))
            old=nodes[j][len(out):]
            keep=sum(b>0 for b in q)
            assert q==[len(v) for v in old[:keep]]+[0]*(len(q)-keep)
            assert sum(len(v) for v in old[keep:])==waste
            for discarded in old[keep:]:
                for name in discarded:
                    ledger["drop_"+name]+=1
            nodes[j]=old[:keep]+[[] for _ in q[keep:]]
            paths[j],tokens[j],marked[j]=q,z,flag
            done[j]+=len(out)
            cur=[4]*done[j]+q
            for a,b in zip(cur,optimistic[j][r.get("gate","prefix")]):
                assert a<=b
        assert next(preds,None) is None
    assert next(consumed,None) is None and done==list(map(len,d["reference"]))
    assert not any(nodes) and len(tickets)==64 and graph==len(r["preds"])
    assert rows*2==r["rows"]["core"]
    totals=Counter()
    for j,c in enumerate(ledgers):
        c["run_saved"]=sum(d["initial"][j])
        for name in ("saved","partial_root","partial_draft","full_root","full_draft"):
            assert c["run_"+name]==c["use_"+name]+c["drop_"+name]
        assert sum(v for k,v in c.items() if k.startswith("use_"))==4*done[j]
        assert c["behind_full"]>=c["behind_root"]>=c["behind_prefix"]==0
        assert c["behind_"+r.get("gate","prefix")]==0
        assert not c["drop_partial_root"] and not c["drop_full_root"]
        totals.update(c)
    assert 2*sum(v for k,v in totals.items() if k.startswith("drop_"))==r["stats"].get("waste",0)
    cold=sum(ledgers[8:],Counter())
    assert cold["run_partial_draft"]>=sum("root" in v for v in witness[8:])
    summary=dict(nonresident_outputs=sum(done[8:]),partial_root=cold["run_partial_root"],
        partial_draft=cold["run_partial_draft"],useful=cold["use_partial_draft"],
        rejected=cold["drop_partial_draft"],all_drafts=cold["run_full_draft"]+cold["run_partial_draft"])
    for g in GATES:
        summary[g]=dict(users=sum(g in v for v in witness[8:]),late=cold["behind_"+g],
                        first=sum(g in v and v[g]["index"]==0 for v in witness[8:]))
    return dict(mode=r["policy"],rate=r["rate"],gate=r.get("gate","prefix"),summary=summary,
                records=[dict(user=j,rows=dict(c),first_gap=witness[j]) for j,c in enumerate(ledgers)])


def analyze(root,tag):
    f=root/(tag+".json")
    d=json.loads(f.read_text())
    a=json.loads((root/(tag+"_audit.json")).read_text())
    assert d["status"]=="ok" and digest(f)==a["sha256"]
    sz=sizes(d)
    values=[]
    for r,y in zip(d["runs"],a["samples"],strict=True):
        if r["policy"] not in MODES:
            continue
        checked=check_gate(d,r,sz) if "gate" in r else audit_row(d,r,sz)
        assert json.loads(json.dumps(checked))==y
        values.append(trace(d,r))
    return dict(tag=tag,sha256=a["sha256"],values=values)


def table(results):
    print("# 哪些部分就绪的投机行实际保留到了 R32\n")
    print("每行只统计新到的 16 位请求。最后四列为固定实测图步和就绪时间表的必要条件。")
    print("即使给出正确的草稿、无限行预算与更宽松的前缀规则，仍无法在原时刻交付的用户数与输出数。")
    print("该计算不产生新的设备时延，也不估计改换策略后的实际达标率。")
    for result in results:
        print("\n## "+result["tag"]+"\n")
        print("| 限额 | 格式 | 实测条件 | 新到输出 | 提前根行 | 提前后继行 | 保留 | 丢弃 | full 用户 | full 输出 | root 用户 | root 输出 |")
        print("|---|---|---|"+"---:|"*9)
        for row in sorted(result["values"],key=lambda x:(-x["rate"],x["mode"],x["gate"])):
            v=row["summary"]
            limit=str(row["rate"]) if row["rate"] else "不限"
            print(f'| {limit} | {row["mode"]} | {row["gate"]} | {v["nonresident_outputs"]} | '
                  f'{v["partial_root"]} | {v["partial_draft"]} | {v["useful"]} | {v["rejected"]} | '
                  f'{v["full"]["users"]} | {v["full"]["late"]} | {v["root"]["users"]} | {v["root"]["late"]} |')


if __name__=="__main__":
    if "--test" in sys.argv:
        unit()
    else:
        results=[analyze(Path(sys.argv[1]),tag) for tag in sys.argv[2:] if tag!="--table"]
        assert results
        if "--table" in sys.argv:
            table(results)
        else:
            print(json.dumps(results,indent=2))
