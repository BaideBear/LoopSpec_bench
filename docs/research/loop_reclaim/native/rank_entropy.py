"""Sensitivity of byte results to the raw anchor and the scalar coding rule."""
from pathlib import Path
import json
from statistics import mean
import sys
import numpy as np
from eot_inputs import digest
from rank_codec import AXES,N,predict,order


def ent(x):
    h=np.bincount(x.reshape(-1))
    p=h[h>0].astype(np.float64)/x.size
    return float(-(p*np.log2(p)).sum())


def collect(root,record):
    results=[]
    for item in record["rows"]:
        path=root/item["file"]
        assert digest(path)==item["sha256"]
        x=np.load(path,allow_pickle=False)
        for row in item["blocks"]:
            b=row["band"]
            p=row["packets"]
            v=x[row["block"],8*b:8*b+8,row["window"]].copy()
            e=ent(v)
            # Cost of using the packet's own generic exponent code for
            # the anchor. Add 2 bytes for its width and start exponent.
            # This is a size estimate, not a second measured codec.
            w=p["generic"]["width"]
            base=p["generic"]["base"]
            anchor=order(v,"loop")[0]
            exps=((anchor>>7)-base)&255
            extra=int((exps>=((1<<w)-1)).sum())
            compressed=2+(N//8)*(8+w)//8+extra
            m=p["loop"]
            body=16+N*7*m["width"]//64+2*m["spills"]
            smaller=(body+compressed+63)//64*64
            row_data=dict(id=item["id"],kind=item["kind"],band=b,window=row["window"],block=row["block"],
                          raw=e,anchor=compressed,estimate=smaller,generic=p["generic"]["size"])
            for axis in AXES[1:]:
                z=predict(v,axis)
                row_data[axis]=(ent(order(v,axis)[0])+7*ent(z))/8
            results.append(row_data)
    return results


def table(z):
    print("# 锚点和编码方式会不会改变字节结论\n")
    print("前四个数值列是逐包零阶经验熵，单位为 bit / 元素。"
          "预测方法将锚点与余下七片的整数差分别统计，再按元素数加权。"
          "均未计码表或实际编解码开销，不是实测大小。最后一列使用实测的指数码宽与起点估算首片，"
          "加两字节描述，按 64 字节对齐。在此估算和通用实包间择小，相对通用实包计算减少比例。\n")
    print("| 张量 | 循环 | 原始 | 前一位置 | 打乱循环 | 前一循环 | 锚点编码后择小少传 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for k in ("input","key","value","KV"):
        for b in (-1,0,1,2,3):
            s=[v for v in z if (v["kind"]==k or k=="KV" and v["kind"]!="input")
               and (b==-1 or v["band"]==b)]
            size=sum(v["generic"] for v in s)
            save=sum(max(0,v["generic"]-v["estimate"]) for v in s)
            cells=" | ".join(f"{mean(v[a] for v in s):.3f}" for a in ("raw",*AXES[1:]))
            name="全部" if b==-1 else f"{8*b+1}–{8*b+8}"
            print(f"| {k} | {name} | {cells} | {100*save/size:.2f}% |")


if __name__=="__main__":
    if "--table" in sys.argv:
        table(json.loads(Path(sys.argv[1]).read_text()))
    else:
        print(json.dumps(collect(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text())),indent=2))
