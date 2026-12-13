"""Re-run the scheduling screen from paired device logs. No reconstructed goodput."""
import json
from pathlib import Path
from statistics import mean
import sys

from cutoff_policy import POLICIES
from cutoff_replay import analyze
from eot_inputs import digest

TAGS=[f"wire{n}_{o}" for n in (101,102) for o in (0,1)]
MODES=("kv","exp","delta")
CLOCKS=("floor","fluid","service")
TICKS=(30,40,50)


def report(root):
    out={}
    source={}
    for tag in TAGS:
        a=analyze(root,tag)
        source[tag]=a["sha256"]
        for r in a["rows"]:
            k=(r["format"],r["pacing"],int(r["tick"]),r["policy"])
            assert tag not in out.setdefault(k,{})
            out[k][tag]=r
    cells=[]
    for m in MODES:
        for clock in CLOCKS:
            for tick in TICKS:
                fifo=out[m,clock,tick,"fifo"]
                for p in POLICIES:
                    g=out[m,clock,tick,p]
                    assert list(g)==list(fifo)==TAGS
                    assert all(v["bytes"]==fifo[t]["bytes"] and len(v["order"])==80 for t,v in g.items())
                    lost={t:sorted(v["impossible"]) for t,v in g.items()}
                    base={t:set(v["impossible"]) for t,v in fifo.items()}
                    cells.append(dict(format=m,clock=clock,tick=tick,policy=p,
                        affected=lost,count=sum(map(len,lost.values())),
                        removed=sum(len(base[t]-set(lost[t])) for t in g),
                        added=sum(len(set(lost[t])-base[t]) for t in g),
                        reordered=sum(v["overtakes"] for v in g.values()),
                        mean_root_ms=mean(v["mean_root"] for v in g.values()),
                        max_last_ms=max(v["max_last"] for v in g.values()),
                        behind=sum(v["behind"] for v in g.values())))
    assert len(cells)==len(out)
    here=Path(__file__).resolve().parent
    return dict(traces=source,scripts={f:digest(here/f) for f in (
        "cutoff_policy.py","cutoff_replay.py","cutoff_report.py","gate_envelope.py")},cells=cells)


def table(a):
    index={(r["format"],r["clock"],r["tick"],r["policy"]):r for r in a["cells"]}
    print("# 跨用户重排的条件筛选")
    print()
    print("每种格式 64 次新用户观测，来自两批各 16 人及反序。按原有图步，仅统计至少一个期限已无解的请求数。")
    print("无法据此计算真实达标率。移出与新增相对 FIFO。末列仅改变预估步长。")
    for m in MODES:
        print(f"\n## {m}\n")
        print("| 策略 | floor | fluid | service | service 移出 / 新增 | service 调序数 | 根发起均值 ms | 末笔最慢 ms | service 30 / 40 / 50 ms |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in POLICIES:
            f,u,r=(index[m,c,40,p] for c in CLOCKS)
            ts=" / ".join(str(index[m,"service",tick,p]["count"]) for tick in TICKS)
            print(f'| {p} | {f["count"]} | {u["count"]} | {r["count"]} | {r["removed"]} / {r["added"]} | '
                  f'{r["reordered"]} | {r["mean_root_ms"]:.1f} | {r["max_last_ms"]:.1f} | {ts} |')


if __name__=="__main__":
    x=report(Path(sys.argv[1]))
    if "--table" in sys.argv:
        table(x)
    else:
        print(json.dumps(x,separators=(",",":")))
