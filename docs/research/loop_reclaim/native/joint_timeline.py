"""Draw one matched timeline from recorded host timestamps on the cluster CPU."""
from pathlib import Path
from functools import lru_cache
import json
import sys

from PIL import Image,ImageDraw,ImageFont
from audit_band import audit
from continuation_report import metric

ROOT=Path(sys.argv[1])
path=ROOT/"traffic53.json"
d=json.loads(path.read_text())
assert audit(path)==json.loads((ROOT/"traffic53_audit.json").read_text())
assert d["cfg"]["seed"]==118
W,H=1840,1090
im=Image.new("RGB",(W,H),"white")
p=ImageDraw.Draw(im)
navy="#132E46"
muted="#496578"
line="#D8E4E9"
teal="#00796B"
blue="#2458A6"
rust="#B03F24"
gold="#945D00"

@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-"+("Bold" if bold else "Regular")+".ttf",size)


def text(x,y,s,size=23,color=navy,bold=False,anchor="lm"):
    p.text((x,y),s,fill=color,font=font(size,bold),anchor=anchor)


def x(t):
    return round(287+(t-460)*.827)


def square(xx,yy):
    p.rectangle([xx-8,yy-8,xx+8,yy+8],fill=blue,outline="white",width=2)


def token(xx,yy):
    p.ellipse([xx-9,yy-9,xx+9,yy+9],fill=navy,outline="white",width=2)


def band(xx,yy):
    p.polygon([(xx,yy-10),(xx+10,yy),(xx,yy+10),(xx-10,yy)],fill=gold)


def deadline(xx,yy):
    for offset in range(-20,21,9):
        p.line((xx,yy+offset,xx,yy+offset+4),fill=rust,width=3)


text(62,58,"One full slot, two unfinished requests",48,navy,True)
text(64,119,"Huginn-3.5B   /   8 full slots and one final-band buffer   /   Trial 53, seed 118, forward order",25,muted)
for xx,mark,s in [(72,band,"Band selected"),(387,square,"Full slot assigned"),(741,token,"Token delivered"),(1079,deadline,"Request 12 deadline")]:
    mark(xx,184)
    text(xx+20,184,s,23,muted)
text(1714,184,"Time in ms",22,muted,anchor="rm")
p.line((62,230,1776,230),fill=line,width=2)
for index,(arm,label) in enumerate((("relay","A     Give request 22 the next full slot"),
                                   ("joint_checked","B     Resume 12 in the full slot and verify 22 in the buffer"))):
    r=next(v for v in d["runs"] if v["rep"]==0 and v["arm"]==arm)
    yy=278+index*344
    text(63,yy,label,30,navy,True)
    text(1714,yy,"First to second",22,muted,True,anchor="rm")
    for t in range(500,1900,200):
        p.line((x(t),yy+47,x(t),yy+248),fill="#EAF0F4",width=2)
        text(x(t),yy+273,str(t),20,muted,anchor="mm")
    for j,y in ((12,yy+95),(22,yy+205)):
        text(65,y,f"Request {j}",26,navy,True)
        first,second=r["times"][j][:2]
        op={action:now for now,changes,*_ in r["events"] for _,q,action in changes if q==j}
        start=op["select"]
        full=op.get("resume",op.get("promote"))
        gap=second-first
        score=metric(r["times"][j],d["arrivals"][j])
        assert score["first"]<=500 and score["passed"]==(gap<=750)
        p.line((x(start),y,x(second),y),fill="#A5B8C5",width=5)
        p.line((x(full),y,x(second),y),fill=blue,width=7)
        if j==12:
            deadline(x(first+750),y)
            text(x(first+750),y-36,f"Due {first+750:.0f}",20,rust,True,"mm")
        band(x(start),y)
        square(x(full),y)
        text(x(full)-12,y-26,f"{full:.0f}",21,blue,True,"rm")
        token(x(first),y)
        token(x(second),y)
        text(x(first)-10,y+32,f"{first:.0f}",21,navy,True,"rm")
        text(x(second)+10,y+32,f"{second:.0f}",21,navy,True)
        text(1714,y,f"{gap:.0f} ms",31,teal if gap<=750 else rust,True,"rm")
    p.line((62,yy+306,1776,yy+306),fill=line,width=2)
text(64,985,"Request 12 meets the 750 ms limit in B. Request 22 waits longer for its second token and still meets the limit.",25,navy,True)
text(64,1034,"Each row stops at token 2. Times are host observations. Same-step submission does not measure hardware overlap.",22,muted)
im.save(ROOT/"joint_timeline.png")
