"""Draw directly from paired measurements on the cluster. No estimated device time."""
from functools import lru_cache
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
report=json.loads((root/"gate_pair.json").read_text())
effects=json.loads((root/"gate_effects.json").read_text())
assert report["last"]==effects["last"]
panels=report["rates"]["20"]["arms"]
records=effects["details"]
image=Image.new("RGB",(1720,1100),"white")
p=ImageDraw.Draw(image)
ink="#143444"
muted="#4C6877"
grid="#D9E3E7"
colors=["#96ADB6","#087165","#2D5395"]
gates=["full","root","prefix"]


@lru_cache(None)
def font(size,bold):
    weight="Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{weight}.ttf",size)


def text(x,y,t,size=24,c=ink,b=False,a="lm"):
    p.text((x,y),str(t),fill=c,font=font(size,b),anchor=a)


def rate(arm,deadline):
    rings=[r[arm] for r in records.values()]
    n=sum(u["critical"]<=deadline for r in rings for u in r["users"])
    return n*1000/sum(r["ms"] for r in rings)


for m in ("kv","exp","delta"):
    for g in gates:
        k=m+"."+g
        assert abs(rate(k,500)-panels[k]["rate"])<1e-8

title="QUEUE 103" if report["last"]==103 else "QUEUES 103 + 104"
text(70,57,f"HUGINN    /    {title}    /    BOTH ORDERS    /    20 GB/s HOST ISSUE LIMIT",23,colors[1],True)
text(70,121,"When should a paused request start computing again?",49,ink,True)
text(70,183,"Each request must meet every token deadline. Only the R32 greedy result is delivered.",27,muted)
for i,(x,label) in enumerate(zip((70,570,1080),("Wait for all four bands","Run the first pending token","Also run eligible drafts"))):
    p.rounded_rectangle((x,237,x+31,265),5,fill=colors[i])
    text(x+47,251,label,25,ink,True)
p.line((70,304,1650,304),fill=grid,width=2)
text(70,350,"On-time requests per second",31,ink,True)
text(70,395,"500 ms first deadline, then +100 ms per token",23,muted)
text(936,350,"Sensitivity to the first deadline",31,ink,True)
text(936,395,"Loop delta KV only, same delivery traces",23,muted)
left=268
scale=53
for t in range(0,11,2):
    x=left+t*scale
    p.line((x,454,x,913),fill=grid,width=2)
    text(x,938,t,22,muted,False,"mm")
for i,(m,name) in enumerate(zip(("kv","exp","delta"),("Raw KV","Exponent KV","Loop delta KV"))):
    top=470+i*155
    text(70,top+53,name,24,ink,True)
    for z,g in enumerate(gates):
        value=panels[m+"."+g]["rate"]
        end=left+scale*value
        y=top+z*39
        p.rounded_rectangle((left,y,end,y+27),4,fill=colors[z])
        text(end+12,y+13,f"{value:.2f}",21,ink,True)
p.line((874,340,874,951),fill=grid,width=2)
x0=1000
x1=1620
y0=910
lo=300
hi=800
def xy(d,r):
    return x0+(x1-x0)*(d-lo)/(hi-lo),y0-r*45


for j in range(0,11,2):
    x,y=xy(lo,j)
    p.line((x,y,x1,y),fill=grid,width=2)
    text(x-17,y,j,22,muted,False,"rm")
for t in range(lo,hi+1,100):
    x,y=xy(t,0)
    text(x,940,t,22,muted,False,"mm")
    if t==500:
        for yy in range(443,909,15):
            p.line((x,yy,x,yy+7),fill=ink,width=2)
for z,g in enumerate(gates):
    key="delta."+g
    ts=sorted({u["critical"] for r in records.values() for u in r[key]["users"] if lo<u["critical"]<=hi})
    h=rate(key,lo)
    points=[xy(lo,h)]
    for t in ts:
        points.append(xy(t,h))
        h=rate(key,t)
        points.append(xy(t,h))
    assert h<10
    points.append(xy(hi,h))
    p.line(points,fill=colors[z],width=(7,10,4)[z],joint="curve")
text(1310,981,"First deadline (ms)",22,muted,False,"mm")
text(70,1040,"Both panels show requests per second. The narrower blue line stays visible where the last two schedules overlap.",23,muted)
image.save(sys.stdout.buffer if sys.argv[2]=="-" else sys.argv[2],format="PNG")
