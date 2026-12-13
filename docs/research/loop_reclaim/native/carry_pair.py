"""Primary matched-payload and shortened-payload contrasts for actual R32 delivery."""
import json
from pathlib import Path
from statistics import mean
import sys
from eot_inputs import digest
from eot_report import aggregate,compare
from carry_inputs import STATES,GATES,FORMATS,config

GROUPS=[(s,g) for g in GATES for s in STATES]
MATCH=[("all","tip"),("tip","reset"),("all","short"),("tip","short"),("reset","fresh"),("all","fresh")]
PAIRS=[(s+"."+g,t+"."+g) for g in GATES for s,t in MATCH]
PAIRS.extend((s+"."+g,s+"."+h) for s in STATES for g,h in (("root","full"),("prefix","root")))


def group(rows,last):
    arms={}
    groups={}
    for s,g in GROUPS:
        k=s+"."+g
        seq=[r for r in rows if (r["state"],r["gate"])==(s,g)]
        assert [(r["batch"],r["rep"]) for r in seq]==[(n,o) for n in range(107,last+1) for o in (0,1)]
        groups[k]=seq
        a=aggregate(seq)
        a.update(**{v:sum(r[v] for r in seq) for v in ("cold_hits","early","initial","retained")},
                 private=mean(r["private"] for r in seq),wait=max(r["max_wait_ms"] for r in seq),
                 integral=sum(r["integral"] for r in seq)*1000/sum(r["ms"] for r in seq))
        a["queues"]={n:aggregate([r for r in seq if r["batch"]==n]) for n in range(107,last+1)}
        arms[k]=a
    pairs={}
    for left,right in PAIRS:
        a,b=arms[left],arms[right]
        x=compare(groups[left],groups[right])
        x["integrated"]=100*(a["integral"]/b["integral"]-1)
        x["queues"]={n:100*(v["rate"]/b["queues"][n]["rate"]-1) for n,v in a["queues"].items()}
        x["direction"]=last==108 and min(x["queues"].values())>0 and sum(c["rate"]>0 for c in x["runs"])>=3
        for v,w in zip(groups[left],groups[right],strict=True):
            if v["state"]==w["state"] or {v["state"],w["state"]}<={"all","tip","reset"}:
                assert v["bytes_by_user"]==w["bytes_by_user"] and v["payload_paths"]==w["payload_paths"]
            assert v["tokens"]==w["tokens"]
        pairs[left+" vs "+right]=x
    return dict(arms=arms,pairs=pairs,screen=all(pairs["all.root vs "+k+".root"]["direction"] for k in ("tip","short")))


def collect(root,last):
    assert last in (107,108)
    files=[]
    allrows=[]
    for n in range(107,last+1):
        copies=[]
        for o in (0,1):
            f=root/f"carry{n}_{o}.json"
            d=json.loads(f.read_text())
            copies.append(d)
            record=json.loads((root/f"carry{n}_{o}_audit.json").read_text())
            assert (record["sha256"],record["file"],record["n"],record["order"])==(digest(f),f.name,n,o)
            assert d["status"]=="ok" and d["cfg"]==config(n,o)
            for r,a in zip(d["runs"],record.pop("samples"),strict=True):
                assert (r["policy"],r["state"],r["gate"])==(a["policy"],a["state"],a["gate"])
                assert r["tokens"]==d["reference"] and r["ms"]==a["ms"]
                budgets=[max(t-d["arrivals"][j]-100*i for i,t in enumerate(ts)) for j,ts in enumerate(r["times"])]
                assert [j for j,v in enumerate(budgets) if v<=500]==a["passed"]
                a["integral"]=sum(min(1.,max(0.,(800-v)/500)) for v in budgets)
                a["bytes_by_user"]=[[(b,size) for u,b,i,size,*_ in r["transfers"] if u==j] for j in range(8,24)]
                a["payload_paths"]=r["payload"]
                allrows.append(a)
            files.append(record)
        x,y=copies
        for k in ("device","sources","model","cohort","torch","triton","inputs","anchors","ids","reference",
                  "arrivals","warm_preds","initial","candidates","marked","events","staging"):
            assert x[k]==y[k],k
        assert x["cfg"]["arms"]==y["cfg"]["arms"][::-1]
        for a,b in zip(x["checkpoint"],y["checkpoint"],strict=True):
            assert a["banks"]==b["banks"]
        for a,b in zip(x["runs"],y["runs"][::-1],strict=True):
            assert all(a[k]==b[k] for k in ("state","policy","gate","rate","formats","tokens","kept",
                                            "kept_ids","kept_flags","payload"))
    assert len(allrows)==len(files)*30
    return dict(last=last,runs=len(allrows),files=files,outputs=sum(a["outputs"] for a in files),
        copies=sum(a["copies"] for a in files),
        results={m:group([r for r in allrows if r["policy"]==m],last) for m in FORMATS})


def table(out):
    print("# 保留投机进度、只保留首个位置、重启的配对测量\n")
    print(f'共 {out["runs"]} 轮，{out["outputs"]:,} 个 R32 输出，{out["copies"]:,} 笔实际传输。主机限额为 20 GB/s。')
    print("同一条件的每秒达标为所有重复的达标总数除以排空总秒数。新用户首项和完成 P95 分轮计算再平均。")
    print("在场为平均完成，等待为最长准入时间，单位 ms。私有上传含每人固定的首尾层，和总上传都按每轮计算。")
    print("积分为首项期限从 300 到 800 ms 均匀平均，其余期限每步增加 100 ms。分次顺序为每批正序和反序。")
    for mode,result in out["results"].items():
        print(f'\n## {mode}\n')
        print("| 状态和执行条件 | 达标 | 每秒达标 | token/s | 首项 P95 | 完成 P95 | 在场 | 等待 | 私有 MB | 总 GB |")
        print("|---|"+"---:|"*9)
        for k,s in result["arms"].items():
            print(f'| {k} | {s["hits"]}/{s["count"]} | {s["rate"]:.3f} | {s["tps"]:.2f} | {s["first95"]:.1f} | '
                  f'{s["p95"]:.1f} | {s["resident"]:.1f} | {s["wait"]:.1f} | {s["private"]/1e6:.2f} | {s["uploads"]/1e9:.4f} |')
        print("\n| 配对 | 分次 % | 队列 % | 每秒达标 | 增 / 减 | token/s | 首项 P95 | 完成 P95 | 在场 | 积分 | 方向 |")
        print("|---|"+"---:|"*10)
        for k,v in result["pairs"].items():
            repeats=" / ".join(f'{r["rate"]:+.2f}' for r in v["runs"])
            batches=" / ".join(f'{t:+.2f}' for t in v["queues"].values())
            status=("通过" if v["direction"] else "未过") if out["last"]==108 else "待第二批"
            print(f'| {k} | {repeats} | {batches} | {v["rate"]:+.2f}% | {v["gain"]} / {v["loss"]} | {v["tps"]:+.2f}% | '
                  f'{v["first95"]:+.2f}% | {v["p95"]:+.2f}% | {v["resident"]:+.2f}% | {v["integrated"]:+.2f}% | {status} |')


if __name__=="__main__":
    x=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(x)
    else:
        print(json.dumps(x,indent=2))
