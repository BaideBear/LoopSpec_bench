"""Validate the packet ledger again without requiring the sampled activations."""
from pathlib import Path
import json
import sys
from eot_inputs import HERE,digest,inputs
from rank_codec import N,HEADER,AXES,aligned


def summarize(d):
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    assert d["status"]=="ok" and d["model"]==meta["model_manifest_sha256"] and d["batch"]==96
    assert all(digest(HERE/k)==v for k,v in (d["source"]|d["codec"]).items())
    assert len(d["rows"])==9
    b,_=inputs(96)
    kinds=["input","key","value"]
    groups={}
    for i,r in enumerate(d["rows"]):
        j=i//3
        assert b.ids[j]==r["id"] and b.fingerprints()[j]==r["fp"]
        assert r["windows"]==[128+64*j,1000-64*j] and r["kind"]==kinds[i%3]
        assert r["shape"]==[4,32,2,8,5280] and len(r["blocks"])==32
        assert len(bytes.fromhex(r["sha256"]))==32
        for ix,item in enumerate(r["blocks"]):
            assert (item["block"],item["band"],item["window"])==(ix//8,ix//2%4,ix%2)
            p=item["packets"]
            assert tuple(p)==AXES
            for mode,z in p.items():
                assert len(bytes.fromhex(z["sha256"]))==32
                w,c=z["width"],z["spills"]
                if mode=="generic":
                    assert 2<=w<=5 and 0<=c<=N and 0<=z["base"]<=256-((1<<w)-1)
                    size=N+N*w//8+c
                else:
                    assert 1<=w<=16 and 0<=c<=N*7//8 and z["base"]==0
                    size=N//4+N*7*w//64+2*c
                assert z["size"]==aligned(HEADER.size+size)
            for k in ([r["kind"],"KV"] if r["kind"]!="input" else ["input"]):
                for band in ("all",str(item["band"])):
                    groups.setdefault((k,band),[]).append({m:z["size"] for m,z in p.items()})
    print("# 相同 BF16 数据包，沿不同轴编码的实际大小\n")
    print("单位为 bit / 元素，含包头、异常和对齐。原始 BF16 为 16。每个预测包的锚点均为一个未经压缩的切片。"
          "择小允许每包在循环差分和通用指数编码中选择较短者，包头已有模式位。KV 是 K、V 两列的等量合计。\n")
    print("| 类型 | 循环 | 包数 | 通用 | 前一位置 | 打乱循环 | 前一循环 | 择小 | 循环胜通用包数 | 择小少传 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in (*kinds,"KV"):
        for band,name in zip(["all","0","1","2","3"],["全部","1–8","9–16","17–24","25–32"],strict=True):
            rows=groups[k,band]
            assert len(rows)==(64 if k=="KV" else 32)*(3 if band=="all" else .75)
            stats={m:sum(r[m] for r in rows) for m in AXES}
            best=sum(min(r["generic"],r["loop"]) for r in rows)
            wins=sum(r["loop"]<r["generic"] for r in rows)
            cells=" | ".join(f"{size*8/(len(rows)*N):.3f}" for size in [*stats.values(),best])
            print(f'| {k} | {name} | {len(rows)} | {cells} | {wins} | {100*(1-best/stats["generic"]):.2f}% |')


if __name__=="__main__":
    summarize(json.loads(Path(sys.argv[1]).read_text()))
