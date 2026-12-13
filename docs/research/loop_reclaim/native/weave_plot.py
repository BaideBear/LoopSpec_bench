"""Draw the paired recovery study from verified records on the cluster."""
import json
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
report=json.loads((root/"weave_report.json").read_text())
held=report["groups"]["held20"]
g=held["summary"]
bound=json.loads((root/"weave_bound.json").read_text())["summary"]["held20"]
assert set(bound)==set(g)
n=g["retry"]["count"]
assert n in (96,192)
im=Image.new("RGB",(1800,1250),"white")
draw=ImageDraw.Draw(im)
ink="#153D4C"
gray="#4E6877"
teal="#087867"
blue="#3B6296"
coral="#B04A21"
light="#DAE5E9"
muted="#7E929B"
mild="#EDF3F4"
gold="#EAC874"


@lru_cache(None)
def font(sz,bold):
    suffix="Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{suffix}.ttf",sz)


def put(x,y,text,size=24,color=ink,bold=False,anchor="lm"):
    draw.text((x,y),str(text),fill=color,font=font(size,bold),anchor=anchor)


modes=[("kv","Direct KV"),("all","Rebuild all"),("low","Shallow pair"),("high","Deep pair"),
       ("early","Upcoming pair"),("late","Later pair"),("retry","Root + restart"),
       ("shuffle","Shuffled choices"),("stripe","Alternate users")]
put(60,52,"HUGINN     /     9 LANES     /     20 GB/s HOST ISSUE BUDGET",23,teal,True)
put(60,111,"Does choosing the recovery depth change service?",52,ink,True)
put(60,176,f"{n//2} histories measured in both orders. Each mixed policy uploads the same total payload.",28,gray)
for x,label,a in [(60,"Reconstruction policy","lm"),(378,"Goodput (requests/s)","lm"),
                 (957,"All on time","rm"),(1155,"GB / run","rm"),(1335,"Step, ms","rm"),
                 (1527,"First P95, ms","rm"),(1735,"End P95, ms","rm")]:
    put(x,250,label,23,gray,True,a)
mx=max(s["rate"] for s in g.values())
for i,(key,label) in enumerate(modes):
    y=310+i*62
    z=g[key]
    special=key in ("retry","shuffle")
    color=teal if key=="retry" else coral if key=="shuffle" else blue if i<2 else muted
    if special:
        draw.rectangle((45,y-28,1755,y+28),fill="#EDF7F5" if key=="retry" else "#FCF2E9")
    put(60,y,label,26,color if special else ink,special)
    w=320*z["rate"]/mx
    draw.rectangle((380,y-14,380+w,y+14),fill=color)
    put(788,y,f'{z["rate"]:.3f}',23,ink,True,"rm")
    values=[f'{z["hits"]}/{n}',f'{z["uploads"]/1e9:.2f}',f'{z["step_ms"]:.2f}',
            f'{z["first95"]:.0f}',f'{z["p95"]:.0f}']
    for x,s in zip((957,1155,1335,1527,1735),values):
        put(x,y,s,25,ink,special,"rm")
draw.line((60,860,1740,860),fill=light,width=3)
hits,post,pre,impossible,expired=bound["retry"]
total=sum(bound["retry"])
assert hits==g["retry"]["cold_hits"] and total==n*40//48
put(60,917,"Where do incoming requests miss their deadline?",34,ink,True)
put(1738,917,f"Root + restart    /    {total} arrivals",23,teal,True,"rm")
parts=[(hits,teal,"On time"),(post+pre,gold,"Potentially recoverable"),
       (impossible,muted,"Too late at entry"),(expired,coral,"Expired before entry")]
x=60
for count,color,label in parts:
    end=x+count*1680/total
    if count:
        draw.rectangle((x,975,end-1,1027),fill=color)
    x=end
for x,(count,color,label) in zip((60,370,885,1315),parts):
    draw.rectangle((x,1067,x+21,1088),fill=color)
    put(x+35,1077,f"{count}   {label}",24,ink,True)
put(60,1153,"Potentially recoverable assumes immediate availability from the next step and perfect speculation on the observed schedule.",23,gray)
put(60,1199,"First deadline 500 ms, then 100 ms per token. New arrivals only for P95. Prefill and initial snapshot creation are excluded.",23,gray)
im.save(sys.stdout.buffer,format="PNG")
