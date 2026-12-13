"""Static evidence view for the two natural-stop batches, rendered on n33."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import json
import sys

root=Path(sys.argv[1])
data=json.loads((root/"eot_report.json").read_text())["held"]
assert list(data["batches"])==["95","96"]
g=data["summary"]
loans=[r for sample in json.loads((root/"eot_origin.json").read_text())
       if sample["n"]>94 for r in sample["loans"]]
assert len(loans)==g["seal"]["soft"]
im=Image.new("RGB",(1740,1120),"white")
draw=ImageDraw.Draw(im)
ink="#173447"
dim="#4E6877"
blue="#375F92"
light="#D5E0E6"
mist="#EFF4F6"
teal="#007765"
orange="#B04A21"


@lru_cache(None)
def font(size,bold):
    suffix="Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{suffix}.ttf",size)


def label(x,y,s,size=25,c=ink,bold=False,anchor="lm"):
    draw.text((x,y),str(s),fill=c,font=font(size,bold),anchor=anchor)


def bar(x,y,width,h,c):
    draw.rounded_rectangle((x,y-h//2,x+width,y+h//2),radius=5,fill=c)


label(57,56,"Can an unverified stop free loop KV early?",47,ink,True)
label(58,119,"Huginn-3.5B    /    32-token cap    /    1,024 history positions    /    36 KV frames    /    Two 48-request batches measured twice",25,dim)
bar(56,251,1628,180,mist)
for i,n in enumerate(("95","96")):
    x=81+813*i
    a=data["batches"][n]["total"]
    label(x,205,f'Batch {n}     {a["early"]} of 48 stopped early',28,ink,True)
    for j in range(48):
        bar(x+15*j,256,12,31,teal if j<a["early"] else light)
    label(x,306,f'{a["tokens"]} generated tokens per run, including stop tokens',23,dim)
label(57,395,"A    Equal memory and admission rule",32,ink,True)
for x,s in ((58,"Policy"),(530,"Goodput (sessions/s)"),(1090,"All deadlines"),(1302,"GB / run"),(1538,"Total reloads")):
    label(x,457,s,23,dim,True,"lm" if x<900 else "mm")
draw.line((57,484,1683,484),fill=light,width=2)
best=max(z["rate"] for z in g.values())
for i,(k,name) in enumerate((("nine","9 lanes, no replacement"),("suppress","10 lanes, suppress prefetch"),
            ("last","10 lanes, last position"),("seal","10 lanes, all positions"),("free","10 lanes, unrestricted"))):
    z=g[k]
    y=526+i*60
    c=teal if k=="seal" else (orange if k=="free" else blue)
    label(58,y,name,25,c,k=="seal")
    w=370*z["rate"]/best
    bar(530,y,w,26,c)
    label(548+w,y,f'{z["rate"]:.2f}',23,c,True)
    for px,s in [(1090,f'{z["hits"]}/192'),(1302,f'{z["uploads"]/1e9:.2f}'),(1538,z["reloads"])]:
        label(px,y,s,25,ink,k=="seal","mm")
draw.line((57,807,1683,807),fill=light,width=2)
label(57,857,"B    First reads after lending based on a predicted stop",32,ink,True)
for i,(v,s) in enumerate(((len(loans),"Loans"),(sum(x["early"] for x in loans),"Read before donor exit"),
    (sum(x["positions"]>1 for x in loans),"Multi-position loans"),
    (sum(x["before_one"] for x in loans),"Read before last position¹"))):
    x=57+i*411
    bar(x,960,392,127,mist)
    label(x+20,939,v,38,teal,True)
    label(x+20,991,s,23,ink)
label(58,1071,"¹ Only while the donor has multiple positions in flight and the predicted stop still holds. Timing excludes initial prefill.",22,dim)
im.save(sys.stdout.buffer,format="PNG")
