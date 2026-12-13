"""Render the measured tradeoff and the matched threshold controls on n33 CPU."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import json
import math
import sys

root=Path(sys.argv[1])
df=json.loads((root/"stretch_report.json").read_text())
ab=json.loads((root/"cap_report.json").read_text())
assert df["last"]==ab["last"]==93 and ab["new_runs"]==40
im=Image.new("RGB",(1760,1350),"white")
draw=ImageDraw.Draw(im)
ink="#122F40"
dim="#486272"
border="#C8D8DF"
mist="#EFF5F7"
teal="#007565"
navy="#365782"
orange="#BA5223"
white="#FFFFFF"


@lru_cache(None)
def font(size,bold):
    suffix="Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{suffix}.ttf",size)


def label(x,y,s,size=25,color=ink,bold=False,anchor="lm"):
    draw.text((round(x),round(y)),str(s),font=font(size,bold),fill=color,anchor=anchor)


def line(x0,y0,x1,y1,color=border,width=2):
    draw.line((x0,y0,x1,y1),fill=color,width=width)


def bar(x,y,w,h,color):
    draw.rounded_rectangle((x,y-h/2,x+w,y+h/2),radius=5,fill=color)


label(60,53,"How early can a request lend its loop KV memory?",47,ink,True)
label(61,114,"Huginn-3.5B   /   32 loops   /   36 frames for 10 requests   /   48 sessions per run   /   1,024 history positions",27,dim)
draw.rounded_rectangle((58,157,1702,375),radius=14,fill=mist)
label(85,196,"All remaining positions are in flight",29,ink,True)
label(845,196,"Lend until correction or completion",24,teal,True)
bar(809,195,25,23,teal)
label(1360,196,"Still in use",24,navy,True)
bar(1325,195,25,23,navy)
for i in range(3):
    x=86+i*550
    left=3-i
    ds=", ".join(str(v*8) for v in range(3,i,-1))
    label(x,250,f'{left} left     Positions at loops {ds}' if left>1 else "1 left     Position at loop 24",24,ink,True)
    for b in range(4):
        v=x+b*122
        bar(v,315,114,56,teal if b<=i else navy)
        label(v+57,315,f"{8*b+1}–{8*b+8}",24,white,True,"mm")

label(60,432,"A    Real uploads with ten requests allowed",33,ink,True)
label(61,481,"The same admission rule is used in both arms. Each workload includes two batches in forward and reverse order.",24,dim)
for x,s in [(61,"Arrival span"),(268,"Replacement"),(563,"Host upload per run (GB)"),(1208,"Reloads"),(1403,"Met all SLOs"),(1620,"Goodput")]:
    label(x,540,s,23,dim,True,"lm" if x<1000 else "mm")
line(60,567,1700,567)
for i,h in enumerate(("3400","4800")):
    g=df["clocks"][h]["summary"]
    y=605+i*124
    label(61,y+25,f"{int(h)/1000:.1f} s",28,ink,True)
    for k,name,c in (("strict","Tail only",teal),("wide","Unrestricted",navy)):
        x=g[k]
        yy=y+50*(k=="wide")
        label(268,yy,name,25,c,True)
        w=x["uploads"]/1e9*3.14
        bar(563,yy,w,26,c)
        label(579+w,yy,f'{x["uploads"]/1e9:.1f}',23,c,True)
        for px,s in [(1208,x["reloads"]),(1403,f'{x["hits"]}/{x["count"]}'),(1620,f'{x["rate"]:.2f}/s')]:
            label(px,yy,s,25,ink,False,"mm")
    line(60,y+87,1700,y+87)
label(60,925,"B    Change only how many outputs may remain when lending starts",33,ink,True)
label(61,974,"Goodput change relative to lending on the last output. Dots show individual runs. The black line marks the pooled result.",24,dim)
pairs=["cap2 vs cap1","cap3 vs cap1"]
bound=max(abs(r["rate"]) for c in ab["clocks"].values() for k in pairs for r in c["pairs"][k]["runs"])
lim=max(5,math.ceil(bound/5)*5)
for i,h in enumerate(("3400","4000")):
    x0=61+i*848
    label(x0,1032,f"{int(h)/1000:.1f} s arrival span",25,ink,True)
    for off,col,n in [(408,navy,"Batch 92"),(581,orange,"Batch 93")]:
        draw.ellipse((x0+off,1024,x0+off+16,1040),fill=col)
        label(x0+off+25,1032,n,21,col)
    cx=x0+422
    half=227
    def scale(t):
        return round(cx+half*t/lim)
    for j in (-1,0,1):
        vx=scale(j*lim)
        line(vx,1075,vx,1203,border if j else dim,2)
        label(vx,1226,f"{j*lim:+.0f}%" if j else "0",21,dim,False,"mm")
    for j,k in enumerate(pairs):
        val=ab["clocks"][h]["pairs"][k]
        yy=1102+j*71
        label(x0,yy,f"Last {2+j} outputs",23,ink,True)
        line(cx-half,yy,cx+half,yy)
        for m,r in enumerate(val["runs"]):
            px=scale(r["rate"])
            py=yy+(-17,-6,6,17)[m]
            col=navy if r["batch"]==92 else orange
            draw.ellipse((px-6,py-6,px+6,py+6),fill=col)
        vx=scale(val["rate"])
        line(vx,yy-24,vx,yy+24,"#0E1822",5)
        label(x0+789,yy,f'{val["rate"]:+.2f}%',24,ink,True,"rm")
line(60,1260,1700,1260)
label(61,1301,"Goodput counts sessions meeting every token deadline per second. Timing excludes initial prefill and snapshot creation.",23,dim)
im.save(sys.stdout.buffer,format="PNG")
