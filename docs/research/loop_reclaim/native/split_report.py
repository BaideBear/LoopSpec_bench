"""Split-band protocol, direct benefits, GPU event coverage and uploaded bytes."""
from collections import Counter
from pathlib import Path
import json
import sys

from audit_split import ARMS
from rolling_report import report,table


PAIRS=(("guarded","guarded_first"),("lead_guarded","guarded"),("predict_guarded","lead_guarded"),
       ("lead24","walk24"),("predict24","lead24"),("guarded","joint_fifo"),
       ("guarded_first","joint_fifo"),("predict_guarded","joint_fifo"),
       ("walk24","joint_fifo"),("predict24","joint_fifo"))


def study(root,last):
    out=report(root,range(69,last+1),ARMS,PAIRS)
    spent={name:Counter() for name in ARMS if name.startswith(("lead","predict"))}
    history=set()
    previous=set()
    overlap={}
    for n in range(1,last+1):
        d=json.loads((root/f"traffic{n:02}.json").read_text())
        if n>=69:
            c=d["cfg"]
            assert c==dict(seed=n+64,cap=8,initial=8,hot=2,pattern="fast",length=1024,
                           backed=True,tick_ms=40.,copy_ms=200/3,n=24,warm=12,
                           horizon_ms=4000,stagger=True,committed=10)
            assert not history.intersection(d["inputs"])
            overlap[n]=len(previous.intersection(d["ids"]))
            audit=json.loads((root/f"traffic{n}_audit.json").read_text())
            for name,z in spent.items():
                for v in audit["arms"][name]:
                    z.update(v["uses"])
                    z.update({k:v[k] for k in ("waves","wait_ms","overlap_ms","half_ms")})
                    for item in v["parts"]:
                        if item["old"]==3:
                            z["guessed"]+=1
                            if item["use"]=="checked":
                                z["guessed_checked"]+=1
        previous.update(d["ids"])
        history.update(d["inputs"])
    for name,z in spent.items():
        assert z["waves"]==sum(z[k] for k in ("checked","admitted","evicted","overwritten"))
        z["share_pct"]=100*z["overlap_ms"]/z["half_ms"] if z["half_ms"] else None
        z["unused_GB"]=(z["evicted"]+z["overwritten"])*32*21120*1024/1e9
        z["wait_per_check_ms"]=z["wait_ms"]/z["checked"] if z["checked"] else None
    out.update(uploads=spent,previous_questions=overlap,histories=len(history))
    return out


def display(out):
    table(out,ARMS[1:])
    print()
    print("## 提前覆盖的 32 层长历史")
    print()
    print("| 方案 | 发起 | 暂存计算使用 | 随重入复用 | 交还时丢弃 | 预测后重传 | 前半段重叠 | 设备等待 ms/次 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name,z in out["uploads"].items():
        overlap="—" if z["share_pct"] is None else f'{z["share_pct"]:.1f}%'
        wait="—" if z["wait_per_check_ms"] is None else f'{z["wait_per_check_ms"]:.3f}'
        print(f'| {name} | {z["waves"]} | {z["checked"]} | {z["admitted"]} | {z["evicted"]} | '
              f'{z["overwritten"]} | {overlap} | {wait} |')


if __name__=="__main__":
    out=study(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        display(out)
    else:
        print(json.dumps(out,indent=2))
