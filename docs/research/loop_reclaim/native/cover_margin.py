"""Retrospective prefix-deadline sensitivity without retuning scheduling or timings."""
import json
from pathlib import Path
import sys
from cover_policy import ARMS


def analyze(root):
    data={name:[] for name in ARMS}
    for n in (89,90):
        d=json.loads((root/f"cover{n}_audit.json").read_text())
        for x in d["samples"]:
            data[x["arm"]].append(x)
    result=[]
    for name,rows in data.items():
        users=[g for x in rows for g in x["gaps"][8:]]
        assert len(rows)==4 and len(users)==160
        scores=[]
        for i in (-100,-50,0,50,100):
            # Includes resident and arriving sessions under identical
            # 100 ms inter-output increments, measured from arrival.
            hits=sum(g["margin"]>=-i for x in rows for g in x["gaps"])
            if not i:
                assert hits==sum(len(x["passed"]) for x in rows)
            scores.append(dict(deadline=500+i,hits=hits,rate=1000*hits/sum(x["ms"] for x in rows)))
        lost=[g for g in users if g["fail"]]
        late=[g for g in lost if g["start"]>500]
        wait=[g for g in lost if any(g["wait"])]
        # Remove only observed no-row intervals after work starts and
        # before the second output. Never credit a wait to an earlier token.
        rescued=[]
        for x in rows:
            for ts,u in zip(x["times"],x["gaps"][8:],strict=True):
                delta=[t-(500+100*i) for i,t in enumerate(ts)]
                assert -max(delta)==u["margin"]
                if max(delta)<=0:
                    continue
                a,b=u["ms"]
                if delta[0]<=a and max(delta[1:])<=a+b:
                    rescued.append(u["j"])
        assert len(rescued)<=len(wait) and len(late)+len(rescued)<=len(lost)
        result.append(dict(arm=name,deadlines=scores,failed=len(lost),late_start=len(late),
                           gaps=len(wait),contracted=len(rescued)))
    return result


def show(result):
    print("| 方案 | 400 ms | 450 ms | 500 ms | 550 ms | 600 ms | 新到失约 | 启动已晚 | 有前两项中途等待 | 仅去掉这些等待后恢复 |")
    print("|---|"+"---:|"*9)
    for x in result:
        scores=" | ".join(str(u["hits"]) for u in x["deadlines"])
        print(f'| {x["arm"]} | {scores} | {x["failed"]} | {x["late_start"]} | {x["gaps"]} | {x["contracted"]} |')


if __name__=="__main__":
    data=analyze(Path(sys.argv[1]))
    if "--table" in sys.argv:
        show(data)
    else:
        print(json.dumps(data,indent=2))
