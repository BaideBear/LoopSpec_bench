"""Hold the available KV and packet size fixed. Vary only traversal order."""
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
import sys
import json
import numpy as np

from eot_inputs import digest
from rank_codec import N,encode,decode


def sequences():
    rng=Random(19731)
    order=[list(range(8)),list(reversed(range(8)))]
    while len(order)<10:
        p=rng.sample(range(8),8)
        if p not in order:
            order.append(p)
    return order


def collect(record,root):
    seq=sequences()
    rows=[]
    for r in record["rows"]:
        file=root/r["file"]
        assert digest(file)==r["sha256"]
        x=np.load(file,allow_pickle=False)
        for z in r["blocks"]:
            block,band,win=z["block"],z["band"],z["window"]
            v=x[block,8*band:8*band+8,win].copy()
            sizes=[]
            hashes=[]
            for p in seq:
                blob=encode(v[p],"loop")
                assert np.array_equal(decode(blob)[np.argsort(p)],v)
                sizes.append(len(blob))
                hashes.append(sha256(blob).hexdigest())
            assert sizes[0]==z["packets"]["loop"]["size"] and hashes[0]==z["packets"]["loop"]["sha256"]
            rows.append(dict(id=r["id"],block=block,kind=r["kind"],band=band,window=win,
                        sizes=sizes,hashes=hashes,generic=z["packets"]["generic"]["size"]))
        print(r["file"],file=sys.stderr)
    return dict(orders=seq,rows=rows)


def table(d,record):
    assert d["orders"]==sequences() and len(d["rows"])==288
    for x,(r,z) in zip(d["rows"],((r,z) for r in record["rows"] for z in r["blocks"]),strict=True):
        assert all(x[k]==r[k] for k in ("id","kind"))
        assert all(x[k]==z[k] for k in ("block","band","window"))
        assert x["sizes"][0]==z["packets"]["loop"]["size"] and x["generic"]==z["packets"]["generic"]["size"]
        assert len(x["sizes"])==len(x["hashes"])==10
        assert all(sz>0 and sz%64==0 for sz in x["sizes"])
        assert x["hashes"][0]==z["packets"]["loop"]["sha256"]
    print("# 只改变八轮的遍历顺序\n")
    print("每一列均按包与通用指数编码择小，单位为 bit / 元素。"
          "八个随机次序只采一次，所有包共用，每个次序整体运行，报告八个总量的均值和范围。"
          "每次编码和解码后都按原顺序逐字核对。\n")
    print("| 张量 | 循环 | 正序 | 逆序 | 随机均值 | 随机范围 | 正序相对随机均值少传 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for kind in ("KV","input"):
        for band in (-1,0,1,2,3):
            rows=[x for x in d["rows"] if (band<0 or x["band"]==band)
                  and (x["kind"]=="input")== (kind=="input")]
            vals=[mean(min(x["generic"],x["sizes"][i]) for x in rows)*8/N for i in range(10)]
            f,r,*rnd=vals
            label="全部" if band<0 else f"{8*band+1}–{8*band+8}"
            print(f"| {kind} | {label} | {f:.3f} | {r:.3f} | {mean(rnd):.3f} | "
                  f"{min(rnd):.3f}–{max(rnd):.3f} | {100*(1-f/mean(rnd)):.2f}% |")


if __name__=="__main__":
    record=json.loads(Path(sys.argv[1]).read_text())
    if "--table" in sys.argv:
        table(json.loads(Path(sys.argv[2]).read_text()),record)
    else:
        print(json.dumps(collect(record,Path(sys.argv[2])),separators=(",",":")))
