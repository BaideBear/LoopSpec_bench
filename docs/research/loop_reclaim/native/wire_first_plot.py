"""Build the single-order figure from n33 audited outputs."""
import json
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

im=Image.new("RGB",(1680,1140),"white")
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




root=Path(sys.argv[1])
d=json.loads((root/"wire_first.json").read_text())
w=json.loads((root/"wire_demand.json").read_text())[0]
assert w["digest"]==d["sha256"]
put(68,57,"HUGINN   /   32 LOOPS   /   QUEUE 101   /   FORWARD ORDER ONLY",23,teal,True)
put(68,119,"The benefit depends on the host issue limit",49,ink,True)
put(68,177,"8 resident and 16 returning requests. Each method serves the same queue once per condition.",28,gray)
items=[("kv","Raw KV"),("exp","Exponent KV"),("delta","Loop delta KV"),
       ("xd","Delta input + projection"),("one","Project R1–8"),("path","Path choice"),("permuted","Shuffled choice")]
for col,rate in enumerate(("20","0")):
    x=68+col*814
    g=d["rates"][rate]["summary"]
    put(x,261,"20 GB/s host issue cap" if not col else "Uncapped host issue",30,ink,True)
    put(x+499,304,"On time / s",21,gray,True,"rm")
    put(x+599,304,"Hits",21,gray,True,"rm")
    put(x+721,304,"Token/s",21,gray,True,"rm")
    for i,(a,label) in enumerate(items):
        row=g[a]
        y=350+50*i
        hue=dict(delta=teal,exp=blue,kv=ink).get(a,muted)
        if a=="delta":
            draw.rounded_rectangle((x-10,y-22,x+734,y+22),radius=8,fill="#E4F3ED")
        put(x,y,label,22,ink,a=="delta")
        draw.rectangle((x+244,y-9,x+437,y+9),fill=mild)
        draw.rectangle((x+244,y-9,x+244+193*row["rate"]/10,y+9),fill=hue)
        put(x+499,y,f'{row["rate"]:.2f}',23,ink,True,"rm")
        put(x+599,y,f'{row["hits"]}/24',22,ink,False,"rm")
        put(x+721,y,f'{row["tps"]:.1f}',22,gray,False,"rm")
draw.line((68,701,1610,701),fill=light,width=2)
put(68,755,"Can reordering match the first-use times of loop delta KV?",33,ink,True)
put(68,808,"Lower bound on GB/s at fixed admissions",24,gray,True)
x=375
scale=120
for val in (18,19,20,21,22,23):
    xp=x+(val-18)*scale
    draw.line((xp,848,xp,1040),fill=coral if val==20 else light,width=3 if val==20 else 2)
    put(xp,1064,val,21,gray,False,"mm")
for i,(mask,label) in enumerate((("0","Exponent KV"),("8","Delta only on R25–32"),
                                ("12","Delta only on R17–32"),("15","Loop delta KV"))):
    y=873+48*i
    v=w["controls"][mask]["admit"]["gbs"]
    xp=x+(v-18)*scale
    color=teal if v<=20 else coral
    draw.ellipse((xp-8,y-8,xp+8,y+8),fill=color)
    dx=18 if v>20 else -18
    put(xp+dx,y,f"{v:.2f}",23,color,True,"lm" if dx>0 else "rm")
    put(68,y,label,23,ink)
put(1115,866,"20 GB/s boundary",25,coral,True)
for i,s in enumerate(("A bound above 20 rules out matching","this calendar by reordering alone.","A lower value leaves the test open.","It does not predict throughput.")):
    put(1115,915+i*39,s,24,gray)
im.save(sys.argv[2])
