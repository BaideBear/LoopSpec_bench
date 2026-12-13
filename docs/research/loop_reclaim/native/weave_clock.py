"""Host issue-time sensitivity only. Never predict token latency from these clocks."""
from pathlib import Path
from statistics import mean
import json
import sys

from weave_policy import masks,BYTES

PAIRS=(("retry","shuffle"),("early","late"),("retry","low"),("retry","stripe"))


def replay(r,bits,cap):
    # Replay the offer order without worker overhead or extra CUDA backpressure.
    due=0.
    result={}
    charged=0
    for (j,b,slot,s,a,z),(offer,begin,end,size) in zip(r["transfers"],r["issues"],strict=True):
        assert size==s
        t=max(offer,due)
        count=s if b<0 else (BYTES//2 if b in bits[j] else BYTES)
        result[j,b]=(t,charged)
        charged+=count
        due=t+count/(cap*1e6)
    return result,charged


def explain(d,r,lhs,rhs):
    assert r["rate"]==20 and r["policy"] in (lhs,rhs)
    cfg=d["cfg"]
    a,b=[masks(p,d["initial"],cfg["seed"]) for p in (lhs,rhs)]
    left,s=replay(r,a,20)
    right,t=replay(r,b,20)
    assert s==t==sum(q[3] for q in r["issues"])
    # Difference of two maxima over suffixes of the fixed FIFO. Check
    # every transaction including the first, the tail and unused bands.
    lowest=highest=0
    for j,depth,*_ in r["transfers"]:
        x,c=left[j,depth]
        y,f=right[j,depth]
        delta=c-f
        highest=max(highest,delta)
        lowest=min(lowest,delta)
        assert (delta-highest)/2e7-1e-5<=x-y<=(delta-lowest)/2e7+1e-5
    first_read={}
    first_step={}
    first_graph={}
    for tick,(now,joined,done,loads,rows,end,marked) in enumerate(r["events"]):
        for j,i,path,k in rows:
            for u in path[:k]:
                first_read.setdefault((j,u),now)
                first_step.setdefault((j,u),tick)
                first_graph.setdefault(j,tick)
    entries=[]
    for j in range(8,cfg["n"]):
        root=d["initial"][j][0]
        bands=[u for q,u,*_ in r["transfers"] if j==q and u>=0]
        assert sorted(bands)==list(range(4)) and bands[0]==root
        assert first_step[j,root]==first_graph[j]
        def gap(k):
            return left[j,k][0]-right[j,k][0]
        begin=r["times"][j][0]
        critical=list(range(root,4))
        assert all(first_read[j,k]<begin for k in critical)
        entries.append(dict(j=j,root=root,changed=a[j]!=b[j],root_changed=(root in a[j])!=(root in b[j]),
            first=gap(root),second=gap(bands[1]),last=gap(bands[-1]),spine=gap(3),
            before=sum(abs(gap(k))>.01 for k in critical),visits=len(critical),
            useful=sum((j,k) in first_read for k in bands)))
    return dict(n=d["n"],rep=r["rep"],base=r["policy"],entries=entries)


def evaluate(root,last):
    out={}
    for tag,ns in ([("dev",[97]),("held",list(range(98,last+1)))] if last>97 else [("dev",[97])]):
        out[tag]={}
        for l,r in PAIRS:
            traces=[]
            for n in ns:
                d=json.loads((root/f"weave{n}.json").read_text())
                traces.extend(explain(d,x,l,r) for x in d["runs"] if x["rate"]==20 and x["policy"] in (l,r))
            assert len(traces)==4*len(ns)
            entries=[e for t in traces for e in t["entries"]]
            def distribution(k):
                values=[x[k] for x in entries]
                return dict(earlier=sum(v<-.01 for v in values),later=sum(v>.01 for v in values),
                         equal=sum(abs(v)<=.01 for v in values),mean=mean(values),absolute=mean(map(abs,values)),
                         max_abs=max(map(abs,values)))
            out[tag][l+" vs "+r]=dict(count=len(entries),changed=sum(e["changed"] for e in entries),
                root_changed=sum(e["root_changed"] for e in entries),
                before=sum(e["before"] for e in entries),visits=sum(e["visits"] for e in entries),
                **{k:distribution(k) for k in ("first","second","last","spine")},traces=traces)
    return out


def show(d):
    print("# 固定主机请求时间和 FIFO 顺序，改变相同用量的表示选择\n")
    print("| 组 | 比较 | 新请求轮次 | 选段改变 | 根段表示改变 | 根段提交改变 | 第二笔循环段提交改变 | R32 段提交改变 | 通往首项的各段提交改变 |")
    print("|---|---|"+"---:|"*7)
    for tag,group in d.items():
        for name,x in group.items():
            n=x["count"]
            print(f'| {tag} | {name} | {n} | {x["changed"]} | {x["root_changed"]} | '
                  f'{n-x["first"]["equal"]} | {n-x["second"]["equal"]} | {n-x["spine"]["equal"]} | '
                  f'{x["before"]}/{x["visits"]} |')
    print("\n| 组 | 比较 | 根段平均绝对差 ms | 第二笔平均绝对差 ms | R32 段平均绝对差 ms | R32 段提前 / 延后 |")
    print("|---|---|"+"---:|"*4)
    for tag,group in d.items():
        for name,x in group.items():
            print(f'| {tag} | {name} | {x["first"]["absolute"]:.3f} | {x["second"]["absolute"]:.3f} | '
                  f'{x["spine"]["absolute"]:.3f} | {x["spine"]["earlier"]} / {x["spine"]["later"]} |')


if __name__=="__main__":
    d=evaluate(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(d)
    else:
        print(json.dumps(d,separators=(",",":")))
