"""Causal readout cache for alternate prefix schedules, on n33 only."""
import json
import sys
from pathlib import Path
from collections import Counter
from audit_chain_runtime import update


class Paths:
    def __init__(self,d):
        self.d=d
        self.p={j:row[:] for j,row in enumerate(d["initial"])}
        self.t={j:row[:] for j,row in enumerate(d["candidates"])}
        self.left=dict(enumerate(d["work"]))
        self.out=[[] for _ in self.p]
        self.times=[[] for _ in self.p]
        self.waste=0
        self.errors=0

    def key(self,j,i):
        # Last committed token is also the root. Its absolute position
        # is the number of prior outputs, independent of the graph order.
        prefix=self.d["base"][j]+self.out[j]
        assert prefix[-1]==self.t[j][0]
        return (j,tuple(prefix+self.t[j][1:i+1]),tuple(self.p[j][:i+1]))

    def step(self,j,ys,t):
        u=len(self.out[j])
        p,ts,ok,lost,bad=update(self.t[j],self.p[j],list(range(len(ys))),ys,u,self.d["work"][j])
        self.p[j]=p
        self.t[j]=ts
        self.left[j]-=len(ok)
        self.out[j].extend(ok)
        self.times[j].extend([t]*len(ok))
        self.waste+=lost
        self.errors+=int(bad)

    def check(self):
        for j,seq in enumerate(self.out):
            assert len(seq)==self.d["work"][j] and not self.p[j]
            base=self.d["base"][j]
            assert base+seq==self.d["reference"][j][:len(base)+len(seq)]


def record(d,r,db):
    assert r["match"] and r["checked"]
    state=Paths(d)
    ticks=iter(r["preds"])
    cells=0
    for t,entries,done,moves,rows,end in r["events"]:
        if not any(k for j,l,p,k in rows):
            continue
        pred=iter(next(ticks))
        for j,l,p,k in rows:
            assert state.p[j]==p
            if k:
                ys=[]
                for i in range(k):
                    y=next(pred)
                    key=state.key(j,i)
                    assert db.setdefault(key,y)==y,("unstable prediction",key,db[key],y)
                    ys.append(y)
                state.step(j,ys,end)
                cells+=k
        assert next(pred,None) is None
    state.check()
    assert next(ticks,None) is None and state.times==r["times"]
    return cells


def index(d):
    db={}
    total=sum(record(d,r,db) for r in d["runs"])
    return db,total


def lookup(state,j,k,db):
    # Stop at the first mismatch. Later outputs in this graph are
    # discarded by advance() regardless of their values.
    ys=[]
    for i in range(k):
        key=state.key(j,i)
        y=db[key]
        ys.append(y)
        if i+1<len(state.t[j]) and y!=state.t[j][i+1]:
            ys.extend([None]*(k-i-1))
            break
    return ys


def check_index(d,db):
    visible=after=0
    for r in d["runs"]:
        state=Paths(d)
        ticks=iter(r["preds"])
        for t,entries,done,moves,rows,end in r["events"]:
            if not any(k for j,l,p,k in rows):
                continue
            pred=iter(next(ticks))
            for j,l,p,k in rows:
                assert state.p[j]==p
                if k:
                    ys=lookup(state,j,k,db)
                    for y in ys:
                        v=next(pred)
                        if y is None:
                            after+=1
                        else:
                            assert y==v
                            visible+=1
                    state.step(j,ys,end)
            assert next(pred,None) is None
        state.check()
        assert state.times==r["times"] and next(ticks,None) is None
        assert state.waste*2==r["stats"].get("waste",0)
    return visible,after


def measure(root,n):
    d=json.loads((root/f"traffic{n}.json").read_text())
    assert d["status"]=="ok"
    db,total=index(d)
    live,lost=check_index(d,db)
    assert live+lost==total
    shallow={}
    for (j,prefix,depths),y in db.items():
        shallow.setdefault((j,prefix,depths[-1]),set()).add(y)
    clashes=Counter(depth for (_,_,depth),ys in shallow.items() if len(ys)>1)
    assert not clashes[3]
    missing=[]
    for i,r in enumerate(d["runs"]):
        alt={}
        for other in d["runs"]:
            if other["arm"]!=r["arm"]:
                record(d,other,alt)
        own={}
        record(d,r,own)
        missing.append(dict(arm=r["arm"],rep=r["rep"],exclusive=len(own.keys()-alt.keys()),
                            keys=len(own)))
    return dict(batch=n,readouts=total,checked=live,discarded=lost,keys=len(db),
                compact=len(shallow),conflicts=[clashes[i] for i in range(4)],missing=missing)


def table(data):
    print("| 批次 | 全部读出 | 纠错点后丢弃 | 含左侧深度的键 | 仅本位置深度的键 | 后者冲突 R8 / R16 / R24 / R32 | 移除本方法后单轮最多缺键 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for x in data:
        conflict=" / ".join(map(str,x["conflicts"]))
        print(f'| {x["batch"]} | {x["readouts"]} | {x["discarded"]} | {x["keys"]} | '
              f'{x["compact"]} | {conflict} | {max(t["exclusive"] for t in x["missing"])} |')


if __name__=="__main__":
    data=[measure(Path(sys.argv[1]),n) for n in (85,86,87)]
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,indent=2))
