"""Reconstruct the first use of each predicted-end loan and its donor's next milestone."""
import json
from pathlib import Path
import sys


def trace(row,audit):
    events=row["events"]
    active=[{j:p for j,l,p,k in e[4]} for e in events]
    used=[{(j,b) for j,l,p,k in e[4] for b in p[:k]} for e in events]
    changes=[{i:(j,b) for j,b,i in e[3]} for e in events]
    def until(tick,cond):
        return next((s for s in range(tick+1,len(events)) if cond(s)),len(events))
    result=[]
    assert len(row["drops"])==len(audit["records"])
    for drop,c in zip(row["drops"],audit["records"],strict=True):
        tick,j,b,i,v,h=drop
        t=tick-1
        assert (t,j,b,v)==(c["tick"],c["victim"],c["band"],c["recipient"])
        if c["kind"]!="soft":
            continue
        assert j in events[t][6] and min(active[t][j])>b
        assert changes[t][i]==(v,h) and (v,h) not in used[t]
        end=until(t,lambda s:j not in active[s])
        revoke=until(t,lambda s:j not in events[s][6])
        assert revoke<=end
        last=t if c["span"]==1 else until(t,lambda s:s>=revoke or len(active[s][j])==1)
        # Stop at the next overwrite or retirement, never attribute a
        # second upload of the same logical key to the original transfer.
        out=until(t,lambda s:i in changes[s] or v not in active[s])
        first=until(t,lambda s:(v,h) in used[s])
        actual=first<out
        if c["again"] is not None:
            assert revoke<=c["again"]<end
        result.append(dict(tick=t,donor=j,donated=b,slot=i,receiver=v,loaded=h,
            positions=c["span"],read=first if actual else None,exit=end,
            stop_end=revoke,one_or_end=last,revoked=revoke<end,reload=c["again"],
            same=j==v,early=actual and first<end,
            before_one=actual and first<last,while_marked=actual and first<revoke))
    assert len(result)==audit["soft"]
    return result


def make(path,last):
    data=[]
    for n in range(94,last+1):
        d=json.loads((path/f"eot{n}.json").read_text())
        a=json.loads((path/f"eot{n}_audit.json").read_text())
        for r,x in zip(d["runs"],a["samples"],strict=True):
            if r["arm"]!="seal":
                continue
            assert (r["arm"],r["rep"])==(x["arm"],x["rep"])
            loans=trace(r,x)
            data.append(dict(n=n,rep=r["rep"],loans=loans))
    return data


def table(data):
    print("| 批次 | 次序 | 预测覆盖 | 曾读 | 原用户尚在场时读 | 仍预计结束时读 | 多位置 | 缩至一项或撤销前读 | 原标记撤销 | 重载 |")
    print("|"+"---:|"*10)
    def line(n,rep,g):
        def total(key):
            return sum(int(x[key]) for x in g)
        mult=[x for x in g if x["positions"]>1]
        assert all(not x["before_one"] or x["positions"]>1 for x in g)
        print(f'| {n} | {rep} | {len(g)} | {sum(x["read"] is not None for x in g)} | '
              f'{total("early")} | {total("while_marked")} | {len(mult)} | {total("before_one")} | '
              f'{total("revoked")} | {sum(x["reload"] is not None for x in g)} |')
    for x in data:
        line(x["n"],x["rep"]+1,x["loans"])
    line("验证","合计",[e for x in data if x["n"]>94 for e in x["loans"]])


if __name__=="__main__":
    data=make(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,indent=2))
