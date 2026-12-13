"""Pair new users by immutable history and replication, never by admission rank."""
from collections import Counter
from pathlib import Path
import json
import sys

PAIRS=(("pool","rank9"),("guard","rank9"),("pool","nine"),("guard","nine"))


def analyze(root,last):
    data=[]
    for n in range(85,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        for left,right in PAIRS:
            for r,x in zip(d["runs"],a["samples"],strict=True):
                if r["arm"]!=left:
                    continue
                y,=[q for q in a["samples"] if q["arm"]==right and q["rep"]==x["rep"]]
                tenth={}
                for now,entered,done,moves,rows,end in r["events"]:
                    if len(rows)==10 and entered:
                        j=entered[-1]
                        assert j==rows[-1][0] and j not in tenth
                        assert abs(now-x["waits"][j-8]-d["arrivals"][j])<1e-5
                        tenth[j]=now
                assert [k for k in x["passed"] if k<8]==[k for k in y["passed"] if k<8]==list(range(8))
                rows=[]
                for j in range(8,48):
                    old=y["times"][j-8]
                    new=x["times"][j-8]
                    ahead=y["waits"][j-8]-x["waits"][j-8]
                    achieved=j in x["passed"]
                    original=j in y["passed"]
                    assert achieved==all(t<=500+100*i for i,t in enumerate(new))
                    assert original==all(t<=500+100*i for i,t in enumerate(old))
                    rows.append(dict(user=j,tenth=j in tenth,depth=d["initial"][j][0]*8,
                          entry_gain=ahead,first_gain=old[0]-new[0],finish_gain=old[-1]-new[-1],
                          before=original,after=achieved,
                          original_margin=min(500+100*i-t for i,t in enumerate(old)),
                          new_margin=min(500+100*i-t for i,t in enumerate(new))))
                data.append(dict(batch=n,rep=x["rep"],pair=left+" vs "+right,users=rows,
                                 prolonged=x["long"] or y["long"]))
    return data


def aggregate(records):
    c=Counter()
    for x in records:
        gain=x["after"] and not x["before"]
        loss=x["before"] and not x["after"]
        c.update(dict(n=1,gain=gain,loss=loss,passed=x["after"],
                      robust_gain=gain and x["original_margin"]<=-25 and x["new_margin"]>=25,
                      robust_loss=loss and x["original_margin"]>=25 and x["new_margin"]<=-25,
                      entry=x["entry_gain"],first=x["first_gain"],finish=x["finish_gain"],
                      later=x["finish_gain"]< -250,earlier=x["finish_gain"]>250))
    return dict(c)


def report(root,last):
    records=analyze(root,last)
    summaries={}
    for label,ns in (("85",[85]),("86–87",[86,87])):
        if max(ns)>last:
            continue
        for a,b in PAIRS:
            key=a+" vs "+b
            chosen=[x for x in records if x["batch"] in ns and x["pair"]==key]
            assert len(chosen)==2*len(ns)
            cells={}
            for tag,test in (("第十路",True),("其他",False)):
                cells[tag]=aggregate([u for x in chosen for u in x["users"] if u["tenth"]==test])
            both=[u for x in chosen if not x["prolonged"] for u in x["users"]]
            if len(both)<80*len(ns) and both:
                cells["无长步配对全体"]=aggregate(both)
            summaries[label+" "+key]=cells
    return dict(summary=summaries,details=records)


def table(data):
    print("| 批次与对照 | 组别 | 达标 / 次数 | 达标增 / 减 | 两侧余量至少 25 ms 增 / 减 | 入场提前 ms | 首项提前 ms | 完成提前 ms | 完成提前 / 推迟超过 250 ms |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag,cells in data["summary"].items():
        for kind,c in cells.items():
            n=c["n"]
            print(f'| {tag} | {kind} | {c["passed"]}/{n} | {c["gain"]} / {c["loss"]} | '
                  f'{c["robust_gain"]} / {c["robust_loss"]} | {c["entry"]/n:+.1f} | '
                  f'{c["first"]/n:+.1f} | {c["finish"]/n:+.1f} | {c["earlier"]} / {c["later"]} |')


if __name__=="__main__":
    d=report(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(d)
    else:
        print(json.dumps(d,indent=2))
