"""Rebuild all required band accesses and longest valid R32 prefix on n33 CPU."""
from hashlib import sha256
import json
import random
from pathlib import Path
from statistics import mean
import sys

from audit_rotation import payload,p95

HERE=Path(__file__).parent
MODES={"serial":[1,1,1],"first":[1,2],"pair":[2,1],"sweep":[3],"full":[3],"full_path":[]}


def check(trial,row,length):
    path=trial["path"]
    assert path==sorted(set(path),reverse=True) and 0<=min(path)<=max(path)<=3
    c=len(trial["base"])
    p=path[:3]
    tokens=trial["candidates"][:3]
    ref=trial["reference"]
    assert c and ref[:c]==trial["base"] and tokens[0]==ref[c-1]
    assert len(trial["candidates"])==len(path)
    bad=next((i for i in range(1,len(p)) if tokens[i]!=ref[c+i-1]),None)
    count=bad or len(p)
    assert row["stop"]==(bad is not None)
    assert row["verified"]==ref[c:c+count] and row["resumed"]==ref[c+count:c+count+2]
    ts=row["times"]
    assert len(ts)==count and ts==sorted(ts) and ts[0]>0
    mode=row["mode"].removesuffix("_split")
    groups=[]
    start=0
    for width in MODES[mode]:
        if start>=count:
            break
        end=min(len(p),start+width)
        groups.append((start,end))
        assert all(t==ts[start] for t in ts[start:end])
        start=end
    plan=[]
    if mode=="full_path":
        for s in range(4-p[count-1]):
            active=[i for i,x in enumerate(p) if x+s<4]
            plan.append([None,None,s,active])
        heads=head_calls=count
        packs=sum(len(z[3]) for z in plan)
    else:
        for lo,hi in groups:
            for d in range(p[hi-1],4):
                plan.append([lo,hi,d,[i for i in range(lo,hi) if p[i]<=d]])
        heads=groups[-1][1]
        head_calls=len(groups)
        packs=len(plan)
    assert row["steps"]==plan
    visits=[]
    depths=p[:]
    for lo,hi,d,ids in plan:
        for i in ids:
            if mode!="full_path":
                assert depths[i]==d
            assert depths[i]<4 and all(x>depths[i] for x in depths[:i])
            visits.append((i,depths[i]))
            depths[i]+=1
    assert depths[:count]==[4]*count
    assert len(set(visits))==len(visits)
    pre=sum(x==0 for _,x in visits)
    assert row["rows"]==dict(pre=pre,core=len(visits)*2,head=heads)
    assert row["calls"]==dict(pre=pre,core=len(plan)*2,head=head_calls)
    if row["mode"].endswith("_split"):
        assert row["packs"]==row["rows"]
    else:
        assert row["packs"]==dict(pre=pre,core=packs*2,head=head_calls)
    planes=132 if mode.startswith("full") else 4+32*len(plan)
    assert row["host"]==planes*length*21120+payload(c,path)
    return dict(first=ts[0],last=ts[-1],bytes=row["host"],steps=len(plan),rows=len(visits),
                confirmed=count,wasted=sum(i>=count for i,d in visits),width=len(p),rejected=int(bad is not None))


def stats(rows):
    return dict(**{k:mean(x[k] for x in rows) for k in rows[0]},runs=len(rows),
                first95=p95([x["first"] for x in rows]),last95=p95([x["last"] for x in rows]),
                delivered=sum(x["confirmed"] for x in rows))


def audit(d):
    modes=MODES.copy()
    if "stops" in d:
        modes.update(first_split=[1,2],sweep_split=[3])
        rng=random.Random(1897*d["seed"]+61)
        assert d["stops"]==[rng.randint(4,12) for _ in range(d["count"])]
        assert "sweep_recheck.py" in d["sources"]
    assert d["status"]=="ok" and d["groups"]==modes and d["capacity"]==32
    assert d["length"]==1024 and d["band"]==36*21120*d["length"]
    assert d["count"]==len(d["trials"])==len(set(d["inputs"]))==len(set(d["ids"]))==16
    assert {"sweep_bench.py","document_engine.py","window_engine.py","rotation_memory.py"}<=d["sources"].keys()
    for f,digest in d["sources"].items():
        assert sha256((HERE/f).read_bytes()).hexdigest()==digest,f
    schedule=[(rep,k) for rep in (0,1) for k in list(modes)[::1 if rep==0 else -1]]
    cohorts={}
    paired=[]
    for j,t in enumerate(d["trials"]):
        assert j==t["j"] and schedule==[(r["rep"],r["mode"]) for r in t["runs"]]
        for rep in (0,1):
            group={x["mode"]:check(t,x,d["length"]) for x in t["runs"] if x["rep"]==rep}
            if "stops" in d:
                for method in ("first","sweep"):
                    original,split=[next(r for r in t["runs"] if r["mode"]==k and r["rep"]==rep)
                                    for k in (method,method+"_split")]
                    for field in ("steps","verified","resumed","rows","host","calls","stop"):
                        assert original[field]==split[field],field
            base=group["serial"]
            assert len({x["confirmed"] for x in group.values()})==1
            tag="rejected" if base["rejected"] else "complete"
            for key in ("all",tag,"width"+str(base["width"])):
                cohort=cohorts.setdefault(key,{k:[] for k in modes})
                for k,x in group.items():
                    cohort[k].append(x)
            paired.append(dict(j=j,rep=rep,items=group))
    summary={}
    for key,cohort in cohorts.items():
        summary[key]=g={k:stats(xs) for k,xs in cohort.items()}
        for k,v in g.items():
            for col in ("first","last","bytes"):
                v[col+"_change_pct"]=100*(v[col]/g["serial"][col]-1)
            v["last_faster"]=sum(x["last"]<y["last"] for x,y in zip(cohort[k],cohort["serial"],strict=True))
    verified=sum(x["delivered"] for x in summary["all"].values())
    return dict(seed=d["seed"],cases=len(d["trials"]),runs=len(paired)*len(modes),verified=verified,
                continuation=2*len(paired)*len(modes),summary=summary,pairs=paired)


def table(out):
    for label,v in out["summary"].items():
        title={"all":"所有暂停链","complete":"现有候选全部匹配","rejected":"验证中出现错误猜测"}.get(label)
        if not title:
            continue
        if label!="all":
            print()
        print(f'## {title}，{v["serial"]["runs"]//2} 份历史')
        print()
        print("| 方法 | 首项 ms | 最后确认 ms | 首项 P95 | 最后确认 P95 | 主机 GB | 八轮步 | 计算行 | 无效行 | 最后确认变化 | 上传变化 | 更快次数 |")
        print("|---|"+"---:|"*11)
        for k,s in v.items():
            print(f'| {k} | {s["first"]:.2f} | {s["last"]:.2f} | {s["first95"]:.2f} | '
                  f'{s["last95"]:.2f} | {s["bytes"]/1e9:.3f} | {s["steps"]:.2f} | '
                  f'{s["rows"]:.2f} | {s["wasted"]:.2f} | {s["last_change_pct"]:+.2f}% | '
                  f'{s["bytes_change_pct"]:+.2f}% | {s["last_faster"]}/{s["runs"]} |')


if __name__=="__main__":
    out=audit(json.loads(Path(sys.argv[1]).read_text()))
    if "--table" in sys.argv:
        table(out)
    else:
        print(json.dumps(out,indent=2))
