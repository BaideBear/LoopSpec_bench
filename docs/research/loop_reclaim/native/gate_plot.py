"""Show a specific recorded user alongside a conditional same-calendar bound."""
import json
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

im=Image.new("RGB",(1680,1060),"white")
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




from eot_inputs import digest
root=Path(sys.argv[1])
data,=json.loads((root/"gate_clock.json").read_text())
source=root/"wire101_0.json"
assert digest(source)==data["sha256"]
d=json.loads(source.read_text())
r,=[x for x in d["runs"] if x["rate"]==20 and x["policy"]=="delta"]
v,=[x for x in data["values"] if x["rate"]==20 and x["mode"]=="delta"]
w,=v["tests"]["root"]["lost_from_hits"]
j=w["user"]
a=d["arrivals"][j]
first,second=r["times"][j][:2]
assert j==17 and w["position"]==1 and w["initial"]==[2,0] and w["actual"]==second-a
steps=[t for t in w["first_two"] if t["mask"]]
assert len(steps)==6 and steps[0]["graph"]==28 and steps[-1]["graph"]==33
assert steps[1]["end"]==first-a and steps[-2]["end"]==second-a
assert [x["real"][:2] for x in steps[:2]]==[[2],[3,0]]
assert [x["real"][0] for x in steps[2:5]]==[1,2,3]
assert [x["after"][1] for x in steps]==[0,0,1,2,3,4]
put(60,56,"HUGINN   /   QUEUE 101   /   FORWARD ORDER   /   LOOP DELTA KV   /   20 GB/s HOST LIMIT",23,teal,True)
put(60,122,"One graph step determines the second deadline",47,ink,True)
put(60,184,f"Request {j} resumes at R16 with a successor at R0. Each active row advances by eight loops.",28,gray)
col=207
left=359
centers=[left+i*col+col//2 for i in range(6)]
def band(x,y,text,hue,fill):
    draw.rounded_rectangle((x-94,y-37,x+94,y+37),radius=10,fill=fill)
    put(x,y,text,26,hue,True,"mm")
put(60,267,"Graph step",23,gray,True)
put(60,313,"End after arrival (ms)",22,gray)
put(60,391,"Ready at selection",24,ink,True)
put(60,425,"Four eight-loop bands",21,gray)
put(60,520,"First token",26,blue,True)
put(60,614,"Second token",26,teal,True)
put(60,647,"Measured prefix",21,gray)
put(60,755,"Second token",26,coral,True)
put(60,788,"Root-only lower bound",21,gray)
for i,(x,t) in enumerate(zip(centers,steps,strict=True)):
    put(x,267,str(t["graph"]),28,ink,True,"mm")
    put(x,313,f'{t["end"]:.2f}',23,gray,False,"mm")
    for b in range(4):
        u=x-69+b*46
        ok=bool(t["mask"]>>b&1)
        draw.rounded_rectangle((u-20,383,u+20,426),radius=5,fill=ink if ok else mild)
        put(u,404,str((b+1)*8),19,"white" if ok else muted,True,"mm")
    if i<=1:
        band(x,520,"R"+str(8*(1+t["real"][0])),blue,"#E3ECFA")
    if 1<=i<=4:
        band(x,627,"R"+str(8*(1+t["real"][int(i==1)])),teal,"#DCF4ED")
    if t["after"][1]:
        band(x,767,"R"+str(8*t["after"][1]),coral,"#FCEAE0")
    elif i==1:
        put(x,767,"Held at R0",21,gray,True,"mm")
draw.line((60,461,1601,461),fill=light,width=2)
draw.line((60,697,1601,697),fill=light,width=2)
u=(centers[4]+centers[5])//2
draw.line((u,481,u,832),fill=coral,width=3)
put(u-18,492,"600 ms deadline",22,coral,True,"rm")
draw.line((60,850,1601,850),fill=light,width=2)
put(60,903,f'Measured delivery at {w["actual"]:.2f} ms',31,teal,True)
put(840,903,f'Earliest root-only delivery at {w["earliest"]:.2f} ms',31,coral,True)
put(60,965,"The bound keeps the measured graph steps and ready flags, and allows unlimited rows and correct drafts.",25,gray)
put(60,1004,"Dark cells show available KV bands by final loop. Graph columns are ordinal. A live rerun may change their timing.",23,gray)
im.save(sys.argv[2])
