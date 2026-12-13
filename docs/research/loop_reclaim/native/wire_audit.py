"""CPU audit of native KV, exact packet digests, pacing and paired event clocks."""
from collections import Counter
import json
from pathlib import Path
from statistics import median,mean
from hashlib import sha256
import sys

import numpy as np
from eot_inputs import HERE,digest,model
from rank_codec import decode,encode,generic,N
from wire_inputs import batch

MODES=("kv","exp","delta","x","xe","xd")
RAW=2*32*55*1024*96*2


def verify_band(b,tag,folder=None):
    assert b["tag"]==tag and list(b["checks"])==list(MODES)
    assert [(x["rep"],x["mode"]) for x in b["saves"]]==[(r,k) for r in (0,1) for k in MODES[::1-2*r]]
    for k,c in b["checks"].items():
        projected=k.startswith("x")
        raw=k in ("x","kv")
        p=512 if projected else 1024
        full=RAW//(1+int(projected))
        edges=c["edges"]
        assert edges[0]==0 and len(edges)==33 and all(0<=a<z and z%64==0 for a,z in zip(edges,edges[1:]))
        assert c["bad"]==[[0,0],[0,0]] and len(c["compute_ms"])==3
        assert all(ms==0 if k=="kv" else ms>0 for ms in c["compute_ms"])
        if raw:
            assert edges==list(range(0,full+1,full//32))
        else:
            q=c["example"]
            idx=(tag*47+3)%(p-1)
            assert q["file"]==f"{tag}_{k}.npy" and q["packet"]==idx
            assert len(bytes.fromhex(q["sha256"]))==32 and q["size"]%64==0
            if folder is not None:
                x=np.load(folder/q["file"],allow_pickle=False)
                assert x.shape==(8,8,5280) and x.dtype==np.uint16
                options=[generic(x)]
                if k in ("delta","xd"):
                    options.append(encode(x,"loop"))
                blob=min(options,key=len)
                assert sha256(blob).hexdigest()==q["sha256"] and len(blob)==q["size"]
                assert np.array_equal(decode(blob),x)
        saved=[s for s in b["saves"] if s["mode"]==k]
        assert len(saved)==2
        for x in saved:
            assert x["bytes"]==edges[-1] and x["ms"]>0 and x["gpu_ms"]>=x["encode_ms"]>=0
            if raw:
                continue
            assert x["encode_ms"]>0 and x["packets"]==p and x["directory"]==p*5316
            assert 0<=x["ranks"]<=p and (k in ("delta","xd") or x["ranks"]==0)
            assert sum(x["widths"].values())==p and 0<=x["exceptions"]<=N*p
            assert all(1<=int(w)<=16 and v>0 for w,v in x["widths"].items())
        for field in ("bytes","ranks","directory","exceptions","widths"):
            assert saved[0].get(field)==saved[1].get(field)
    for l,r in (("delta","exp"),("xd","xe")):
        assert b["checks"][l]["edges"][-1]<=b["checks"][r]["edges"][-1]
    ordered=[]
    for rep in range(6):
        order=[MODES[(tag+rep+i)%6] for i in range(6)]
        for rate in ((20,0) if (tag+rep)%2 else (0,20)):
            for k in (order[::-1] if rate else order):
                ordered.append((rep,rate,k))
    assert [(x["rep"],x["rate"],x["mode"]) for x in b["series"]]==ordered
    for x in b["series"]:
        assert 0<x["dma_ms"]<=x["ms"] and 0<x["first"]<=x["ms"]
        assert x["host_ms"]>0 and abs(x["host_ms"]-x["ms"])<5
        edges=b["checks"][x["mode"]]["edges"]
        ts=x["issue"]
        assert len(ts)==32 and 0<=ts[0]<ts[-1]<=x["host_ms"]
        for i in range(31):
            paid=(edges[i+1]-edges[i])/20e6 if x["rate"] else 0.
            assert ts[i+1]>=ts[i]+paid-1.e-5
    return True

def summarize(b):
    out={}
    for k,c in b["checks"].items():
        times=[r for r in b["series"] if r["mode"]==k]
        saves=[r for r in b["saves"] if r["mode"]==k]
        out[k]=dict(size=c["edges"][-1],directory=saves[0].get("directory",0),
                    ranks=saves[0].get("ranks",0),save=mean(r["ms"] for r in saves),
                    encode=mean(r["encode_ms"] for r in saves),device=median(c["compute_ms"]))
        for rate in (0,20):
            for metric in ("first","ms","dma_ms","host_ms"):
                out[k][metric+str(rate)]=median(r[metric] for r in times if r["rate"]==rate)
    return out


def audit(file,folder):
    d=json.loads(file.read_text())
    b=batch(100)
    assert d["status"]=="ok" and d["batch"]==100 and d["ids"]==b.ids and d["inputs"]==b.fingerprints()
    assert d["model"]==json.loads((model()/"benchmark_manifest.json").read_text())["manifest_sha256"]
    assert len(d["bands"])==12 and d["staging"]==RAW//2
    assert d["scratch"]==1024*(N*3+5316) and d["aux"]==4*(1024*292+1)
    assert len(d["sources"])==10 and all(digest(HERE/k)==v for k,v in d["sources"].items())
    assert all(verify_band(b,i,folder) for i,b in enumerate(d["bands"]))
    records=[summarize(b) for b in d["bands"]]
    combined={}
    for i in range(5):
        group=records[i::4] if i<4 else records
        combined[i]={k:{field:mean(x[k][field] for x in group) for field in group[0][k]} for k in MODES}
    return dict(sha256=digest(file),measurements=12*6*6*2,words=12*RAW//2,rows=records,average=combined)


def table(report):
    print("# n33 上 1024 位置完整历史的八轮恢复\n")
    print("每条历史每个循环段、每种速率各测六次取中位数，再跨三个用户平均。"
          "全段均值按十二个样本平均，表示单段。保存为正反序两次的墙钟均值。其余为 GPU 事件时间，单位 ms。"
          "大小为十进制 MB，含索引和补齐。\n")
    print("| 循环 | 方法 | MB | 保存 | 编码 | 纯解码及投影 | 不限速首层 | 不限速整段 | 20 GB/s 首层 | 20 GB/s 整段 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i,label in enumerate(("1–8","9–16","17–24","25–32","全段均值")):
        for k,x in report["average"][i].items():
            fields=("save","encode","device","first0","ms0","first20","ms20")
            vals=" | ".join(f"{x[f]:.2f}" for f in fields)
            print(f'| {label} | {k} | {x["size"]/1e6:.2f} | {vals} |')
    print("\n| 循环 | 相对方法 | 差分 KV 少传 | 不限速整段耗时变化 | 20 GB/s 整段耗时变化 |")
    print("|---|---|---:|---:|---:|")
    for i,label in enumerate(("1–8","9–16","17–24","25–32","全段均值")):
        a=report["average"][i]
        for k in ("exp","x","xd"):
            def pct(f):
                return 100*(a["delta"][f]/a[k][f]-1)
            print(f'| {label} | {k} | {-pct("size"):.2f}% | {pct("ms0"):+.2f}% | {pct("ms20"):+.2f}% |')


if __name__=="__main__":
    directory=Path(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2]!="--table" else None
    data=audit(Path(sys.argv[1]),directory)
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,indent=2))
