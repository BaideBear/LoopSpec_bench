"""Plot observed rate interventions only, on n33."""
from pathlib import Path
import json
import sys
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

root=Path(sys.argv[1])
d=json.loads((root/"pace_report.json").read_text())
assert d["runs"]==48 and d["histories"]==96
im=Image.new("RGB",(1740,1020),"white")
draw=ImageDraw.Draw(im)
ink="#173447"
dim="#4E6877"
teal="#007765"
orange="#AC4C25"
blue="#365B92"
gray="#778B95"
light="#DDE7E8"


@lru_cache(None)
def font(size,bold):
    suffix="Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{suffix}.ttf",size)


def txt(x,y,s,size=26,col=ink,b=False,a="lm"):
    draw.text((x,y),s,font=font(size,b),fill=col,anchor=a)


txt(60,52,"HUGINN    /    96 REUSED HISTORIES    /    48 PAIRED RUNS",23,teal,True)
txt(60,115,"Does less KV traffic improve deadline goodput?",52,ink,True)
txt(60,179,"The same FIFO submitter serves all arms. Rate limits apply to host issue times, with one transfer of burst.",27,dim)
items=[("nine","Nine full slots",blue),("last","Last position",gray),
       ("seal","Earlier release",teal),("free","Free eviction",orange)]
for i,(cap,name) in enumerate([("0","Unpaced"),("32","32 GB/s"),("20","20 GB/s")]):
    x=60+550*i
    s=d["conditions"][cap]["summary"]
    assert all(r["count"]==192 and r["rate"]<9 for r in s.values())
    txt(x,260,name,36,ink,True)
    txt(x,317,"All deadlines met / second",25,dim)
    for j,(k,label,color) in enumerate(items):
        y=377+j*72
        txt(x,y,label,23,color,True)
        a=x+169
        w=233*s[k]["rate"]/8
        draw.rectangle((a,y-14,a+w,y+14),fill=color)
        txt(a+w+12,y,f'{s[k]["rate"]:.2f}',24,color,True)
    draw.line((x,650,x+490,650),fill=light,width=3)
    for j,(k,label,color) in enumerate(items):
        y=720+j*47
        txt(x,y,label,23,color,True)
        txt(x+330,y,f'{s[k]["uploads"]/1e9:.2f}',23,ink,a="rm")
        txt(x+479,y,str(s[k]["reloads"]),23,ink,a="rm")
    txt(x+330,678,"GB / run",22,dim,a="rm")
    txt(x+479,678,"Reloads",22,dim,a="rm")
draw.line((60,904,1680,904),fill=light,width=3)
txt(60,941,"Each arm and budget covers two queues in both orders. Reloads are totals across those four runs.",24,dim)
txt(60,979,"Deadlines start 500 ms after arrival, then advance 100 ms per token. Prefill and checkpoint creation are excluded.",24,dim)
im.save(sys.stdout.buffer,format="PNG")
