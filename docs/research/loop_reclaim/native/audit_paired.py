"""Paired arrival-to-token and worst-gap differences, computed on n33 CPU."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean, median
from audit_prompt import audit


def measure(run, i):
    t = run["emitted_ms"][i]
    gaps = [b-a for a,b in zip(t, t[1:])]
    return [v-run["arrivals_ms"][i] for v in t] + [max(gaps), max(gaps[1:])]


def paired(data, pattern, method, control):
    rows = {(r["rep"],r["name"]):r for r in data["runs"] if r["pattern"]==pattern}
    n, k = len(data["samples"]), data["steps"]
    vals = [[] for _ in range(n)]
    for rep in range(data["repeats"]):
        a,b = rows[rep,control],rows[rep,method]
        assert a["tokens"] == b["tokens"] == data["reference"]
        assert a["arrivals_ms"] == b["arrivals_ms"]
        for i in range(n):
            vals[i].append([x-y for x,y in zip(measure(a,i),measure(b,i),strict=True)])
    # One observation per request, even when the same prompt was timed twice.
    delta = [[mean(v) for v in zip(*reps,strict=True)] for reps in vals]
    def describe(col):
        xs = [row[col] for row in delta]
        return dict(mean=round(mean(xs),3), median=round(median(xs),3),
                    minimum=round(min(xs),3),maximum=round(max(xs),3),
                    earlier=sum(x>0 for x in xs),earlier_5ms=sum(x>5 for x in xs),
                    later_5ms=sum(x< -5 for x in xs),
                    earlier_both_orders_5ms=sum(all(row[col]>5 for row in runs) for runs in vals))
    return dict(pattern=pattern,method=method,control=control,requests=n,
                delta_ms=[[round(x,3) for x in row] for row in delta],
                by_token=[describe(col) for col in range(k)],worst_gap=describe(k),
                worst_gap_after_second=describe(k+1))


def plot(panels):
    """Individual paired trajectories. Shared axes and no clipping."""
    limit = 20*(1+int(max(abs(x) for _,p in panels for row in p["delta_ms"] for x in row[:-2])/20))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="660" viewBox="0 0 1020 660">',
           '<rect width="1020" height="660" fill="#ffffff"/>',
           '<g font-family="Arial, sans-serif" fill="#182d3b">']
    def label(x,y,txt,size=13,anchor="start",bold=False):
        weight="bold" if bold else "normal"
        svg.append(f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" text-anchor="{anchor}">{escape(str(txt))}</text>')
    label(35,35,"How much earlier did each token arrive?",24,bold=True)
    label(35,60,"Time saved vs. waiting for full prefill (ms)   /   Positive is earlier   /   Gray lines show 12 requests, blue shows their mean",15)
    for i,(title,panel) in enumerate(panels):
        x0,y0=75+500*(i%2),212+262*(i//2)
        x=lambda j:x0+36*j
        y=lambda a:y0-89*a/limit
        label(x0,y0-104,title,16,bold=True)
        for v in [-limit,-limit//2,0,limit//2,limit]:
            color="#82919b" if not v else "#dbe2e8"
            svg.append(f'<path d="M{x0} {y(v)}h396" stroke="{color}" fill="none"/>')
            label(x0-10,y(v)+4,v,12,"end")
        for j in range(12):
            label(x(j),y0+109,j+1,12,"middle")
        def line(seq,color,width):
            points=" ".join(f"{x(j)},{y(a):.2f}" for j,a in enumerate(seq))
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>')
        for row in panel["delta_ms"]:
            line(row[:-2],"#b4c1cc",1.25)
        means=[row["mean"] for row in panel["by_token"]]
        line(means,"#005daa",3.2)
        for j,avg in enumerate(means):
            svg.append(f'<circle cx="{x(j)}" cy="{y(avg)}" r="3.2" fill="#005daa"/>')
    label(35,620,"Generated token index, measured from each planned arrival. Each request averages two runs in opposite order.",14)
    label(35,643,"Huginn-3.5B   /   32 loops   /   n33 H800   /   Guarded R16 vs. barrier   /   High prefix-cache hit only",13)
    return "\n".join([*svg,"</g></svg>",""])


def main(folder):
    panels, report = [], {}
    for tag,title in [("prompt02","Shared documents"),("prompt03","Private histories"),("prompt05","Cold")]:
        path = folder/(tag+".json")
        assert audit(path)==json.loads((folder/(tag+"_audit.json")).read_text())
        d=json.loads(path.read_text())
        assert d["steps"]==12 and len(d["samples"])==12 and d["repeats"]==2
        report[tag]=[]
        for pattern in d["patterns"]:
            pairs = [("w8","barrier"),("lazy8","barrier")] if tag=="prompt05" else [
                ("guarded","barrier"),("guarded","midpoint"),("midpoint","barrier")]
            for method,control in pairs:
                row = paired(d,pattern,method,control)
                report[tag].append(row)
                if method=="guarded" and control=="barrier":
                    panels.append((title+" / "+pattern,row))
    (folder/"paired.json").write_text(json.dumps(report,indent=1)+"\n")
    (folder/"paired.svg").write_text(plot(panels))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder)
