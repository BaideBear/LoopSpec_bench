"""Render measured token times and per-half upload events on n33 CPU."""
from functools import lru_cache
from pathlib import Path
import json
import sys
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
raw=json.loads((root/"traffic69.json").read_text())
audit=json.loads((root/"traffic69_audit.json").read_text())
assert raw["status"]=="ok"
rep=0
j=22
a=raw["arrivals"][j]
arms=("joint_fifo","walk24","lead24","predict24")
rows={r["arm"]:r for r in raw["runs"] if r["rep"]==rep}
im=Image.new("RGB",(1720,1030),"white")
p=ImageDraw.Draw(im)
navy="#132E45"
blue="#33669D"
teal="#027D73"
pale="#E0EFF0"
orange="#BC5725"
muted="#526B7C"
grid="#D5E0E6"


@lru_cache(None)
def font(size,bold):
    suffix="Bold" if bold else "Regular"
    return ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-"+suffix+".ttf",size)


def label(x,y,s,size=24,color=navy,bold=False,anchor="lm"):
    p.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)


def checkmark(x,y):
    p.polygon([(x-11,y),(x,y-11),(x+11,y),(x,y+11)],fill=orange)


def ruler(start,end,step,top,bottom):
    def scale(t):
        return round(258+1394*(t-start)/(end-start))
    for t in range(start,end+1,step):
        x=scale(t)
        p.line((x,top,x,bottom),grid,2)
        label(x,bottom+24,str(t),22,muted,anchor="mm")
    label(55,bottom+24,"ms since arrival",22,muted)
    return scale


label(55,53,"Three verified tokens before a full slot opens",44,navy,True)
label(55,108,"Huginn-3.5B   /   trace 69, forward order   /   request 22   /   first four token times",26,muted)
p.ellipse((908,149,928,169),teal)
label(944,159,"Before admission",22)
checkmark(1193,159)
label(1215,159,"Full admission",22)
p.ellipse((1424,149,1444,169),blue)
label(1460,159,"After admission",22)
x=ruler(0,600,50,196,515)
for idx,name in enumerate(arms):
    r=rows[name]
    assert j in audit["arms"][name][rep]["passed"]
    full,=[t-a for t,cs,*_ in r["events"] for i,b,z in cs if b==j and i<8]
    y=244+78*idx
    label(55,y,name,27,navy,True)
    p.line((x(0),y,x(600),y),grid,2)
    p.line((x(0),y,x(full),y),teal,4)
    checkmark(x(full),y)
    for t in r["times"][j][:4]:
        ms=t-a
        color=teal if ms<full else blue
        u=x(ms)
        p.ellipse((u-10,y-10,u+10,y+10),color)
        label(u,y-27,str(round(ms)),21,color,True,"mm")
p.line((55,586,1660,586),grid,2)
label(55,631,"predict24   /   one moving band, six execution steps",33,navy,True)
label(55,676,"Each box spans a host-observed step. Bars below show the two GPU copies preparing the next depth.",24,muted)
r=rows["predict24"]
v=audit["arms"]["predict24"][rep]["detail"][str(j)]
assert v["early"]==3
x=ruler(50,350,25,723,930)
label(55,767,"Root progress",24,navy,True)
label(55,848,"First 16 layers",23,muted)
label(55,894,"Last 16 layers",23,muted)
steps=[(begin-a,end-a,path[0]) for begin,_,_,_,_,rs,end in r["events"]
       if v["at"]<=begin<v["full"] for i,path,k in rs if i==8]
assert [d for t,u,d in steps]==v["ran"]==[3,2,3,1,2,3]
for t,u,d in steps:
    lo,hi=x(t),x(u)
    p.rounded_rectangle((lo+2,737,hi-2,796),7,teal if d==3 else pale)
    label((lo+hi)//2,766,f'R{8*d} → {8*(d+1)}',22,"white" if d==3 else navy,True,"mm")
    if d==3:
        p.ellipse((hi-8,803,hi+8,819),teal)
for b,d,k,t,parts,size in r["waves"]:
    if b!=j:
        continue
    for h,(release,start,end) in enumerate(parts):
        y=848+46*h
        assert release<=start<=end
        p.line((x(release-a),y,x(start-a),y),muted,3)
        p.rounded_rectangle((x(start-a),y-11,x(end-a),y+11),3,blue if not h else orange)
for y0 in range(724,921,14):
    p.line((x(v["full"]-a),y0,x(v["full"]-a),y0+7),orange,2)
label(55,996,"All four policies met this request’s prefix deadlines. This example was selected for its three early confirmations.",23,muted)
if "--check" in sys.argv:
    with Image.open(Path(sys.argv[2])) as old:
        assert old.size==im.size and old.tobytes()==im.tobytes()
else:
    im.save(Path(sys.argv[2]))
