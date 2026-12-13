"""Validate the projected histories and summarize repeated band restores, without decoding claims."""
from pathlib import Path
from statistics import median
import json
import sys

from eot_inputs import HERE,digest


def audit(root):
    d=json.loads((root/"folded.json").read_text())
    prev=json.loads((root/"eot96.json").read_text())
    assert d["model"]==prev["model"] and d["batch"]==prev["n"]
    assert d["status"]=="ok" and d["torch"]==prev["torch"] and d["triton"]==prev["triton"]
    assert d["gpu"]==prev["device"] and d["peak"]>0
    assert set(d["files"])=={"folded_kv.py","folded_bench.py","document_engine.py","eot_inputs.py"}
    for f,h in d["files"].items():
        assert digest(HERE/f)==h
    assert d["modes"]==dict(copy=0,full=1,single=1,pair=2,four=4,eight=8)
    modes=list(d["modes"])
    assert len(d["examples"])==3
    data={m:[] for m in modes}
    total=2*32*55*1024*96
    for j,x in enumerate(d["examples"]):
        assert x["id"]==prev["ids"][j] and x["input"]==prev["inputs"][j]
        assert [y["start"] for y in x["rows"]]==[0,8,16,24]
        for y in x["rows"]:
            assert y["bytes"]==dict(direct=2*total,project=total)
            assert list(y["mismatches"])==modes
            assert [(r,key) for r,key,t in y["series"]]==[
                (i,m) for i in range(6) for m in modes[i:]+modes[:i]]
            for mode,(k,v) in y["mismatches"].items():
                assert len(k)==len(v)==32 and all(type(n) is int and 0<=n<=total//64 for n in k+v)
                if mode in ("copy","full"):
                    assert not any(k+v)
                ts=[t for r,m,t in y["series"] if m==mode]
                assert len(ts)==6 and all(0<t<1000 for t in ts)
                data[mode].append(dict(i=j,base=y["start"],k=sum(k),v=sum(v),
                    mismatch_layers=sum(bool(a+b) for a,b in zip(k,v,strict=True)),
                    ms=median(ts),high=max(ts),low=min(ts)))
    summary={}
    for mode,xs in data.items():
        t=median(x["ms"] for x in xs)
        summary[mode]=dict(typical_ms=t,mean_ms=sum(x["ms"] for x in xs)/len(xs),
            **{k:sum(x[k] for x in xs) for k in ("k","v","mismatch_layers")},
            **{b:dict(wins=sum(x["ms"]<y["ms"] for x,y in zip(xs,data[b],strict=True)),
                     ratio=median(y["ms"]/x["ms"] for x,y in zip(xs,data[b],strict=True)))
               for b in ("copy","single")})
    return dict(elements=12*total,timed=12*6*len(modes),summary=summary,detail=data)


def show(d):
    print("# 原生 Huginn 历史重建的逐位核对与计时\n")
    print(f'每种方法核对 {d["elements"]:,} 个 BF16 元素。六种方法一共 {d["timed"]} 次计时。')
    print("\n| 方法 | K 差异 | V 差异 | 有差异层 / 384 | 中位 ms | 相对直接传输 | 快于直接传输 / 12 | 相对逐层 KV 投影 | 快于逐层 / 12 |")
    print("|---|"+"---:|"*8)
    for m,x in d["summary"].items():
        print(f'| {m} | {x["k"]} | {x["v"]} | {x["mismatch_layers"]} | {x["typical_ms"]:.3f} | '
              f'{x["copy"]["ratio"]:.3f}× | {x["copy"]["wins"]} | '
              f'{x["single"]["ratio"]:.3f}× | {x["single"]["wins"]} |')
    print("\n## 三份历史每八轮的恢复耗时中位数，单位 ms\n")
    print("| 历史 | 起始轮次，从零计 | "+" | ".join(d["detail"])+" |")
    print("|"+"---:|"*8)
    for i,x in enumerate(d["detail"]["copy"]):
        print(f'| {x["i"]} | {x["base"]} | '+" | ".join(f'{ys[i]["ms"]:.3f}' for ys in d["detail"].values())+" |")


if __name__=="__main__":
    d=audit(Path(sys.argv[1]))
    if "--table" in sys.argv:
        show(d)
    else:
        print(json.dumps(d,indent=2))
