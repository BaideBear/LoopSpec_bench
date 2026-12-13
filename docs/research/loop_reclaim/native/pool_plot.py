"""Render the measured budget comparison on n33 CPU only."""
from pathlib import Path
from functools import lru_cache
import json
import sys
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
report=json.loads((root/"pool_report.json").read_text())["new"]
assert report["batches"]==[86,87]
arms=report["summary"]
changes=json.loads((root/"pool_users.json").read_text())["summary"]["86–87 guard vs rank9"]
im=Image.new("RGB",(1664,1020),"white")
p=ImageDraw.Draw(im)
ink="#102F43"
dim="#4C6473"
muted="#718999"
teal="#007465"
blue="#255E9C"
orange="#B94A19"
line="#DAE4E7"


@lru_cache(None)
def font(size,bold):
    weight="Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{weight}.ttf",size)


def label(x,y,text,size=26,c=ink,bold=False,anchor="lm"):
    p.text((x,y),text,font=font(size,bold),fill=c,anchor=anchor)


label(64,59,"Serving ten chains with space for nine recurrent KV histories",44,ink,True)
label(64,118,"Huginn-3.5B   /   36 bands, 32 graph rows   /   96 distinct histories in two workload batches, each run in both orders",26,dim)
label(64,196,"Policy",24,dim,True)
label(406,196,"Sessions meeting all deadlines per second",24,dim,True)
for x,s in [(1130,"Passed"),(1360,"Upload (GB)"),(1595,"P95 (ms)")]:
    label(x,196,s,24,dim,True,"rm")
p.line((64,221,1600,221),line,2)
for v in (0,2,4,6,8):
    x=406+67*v
    if v<8:
        p.line((x,225,x,594),line,2)
    label(x,612,str(v),21,dim,False,"mm")

for i,(key,txt,color) in enumerate([
    ("lru","Ten lanes, LRU",muted),("nine","Nine full slots",muted),
    ("rank9","Nine, matched load policy",blue),("pool","Ten, depth-based eviction",muted),
    ("guard","Ten, deadline-triggered",teal)]):
    r=arms[key]
    y=263+i*73
    label(64,y,txt,25,ink,key in ("guard","rank9"))
    x=406+round(67*r["rate"])
    p.rectangle((406,y-15,x,y+15),fill=color)
    label(x+12,y,f'{r["rate"]:.3f}',24,ink,True)
    for a,s in ((1130,str(r["hits"])+"/192"),(1360,f'{r["uploads"]/1e9:.1f}'),(1595,f'{r["p95"]:.0f}')):
        label(a,y,s,25,ink,False,"rm")

p.rounded_rectangle((62,657,1602,890),radius=17,fill="#F1F6F6")
label(92,697,"Deadline-triggered vs. nine lanes with the same load policy",30,ink,True)
label(92,739,"New arrivals only. Each mark is one change in whether a session met every prefix deadline.",23,dim)
for i,(key,desc) in enumerate((("第十路","Admitted as the tenth user"),("其他","Other new arrivals"))):
    row=changes[key]
    y=791+i*53
    label(92,y,desc+f'  (n = {row["n"]})',24,ink)
    for x0,k,c,action in ((600,"gain",teal,"gained"),(1010,"loss",orange,"lost")):
        for a in range(row[k]):
            x=x0+a*21
            p.ellipse((x-8,y-8,x+8,y+8),fill=c)
        label(x0+267,y,str(row[k])+" "+action,23,c,True)
    label(1563,y,f'Net {row["gain"]-row["loss"]:+d}',24,ink,True,"rm")

label(64,933,"Each output i must arrive by 500 + 100 × (i − 1) ms. Rates include queueing, transfers, execution and drain.",23,dim)
label(64,974,"Upload is per run. P95 is the mean of per-run completion percentiles for new arrivals. Initial prefill is excluded.",23,dim)
im.save(sys.argv[2])
