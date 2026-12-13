"""Render paired results on n33, including direction reversals by queue."""
import json
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

im=Image.new("RGB",(1800,1310),"white")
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
d=json.loads((root/"pulse_report.json").read_text())
g=d["groups"]["98+99"]
pair=json.loads((root/"pulse_pairs.json").read_text())["summary"]["98+99"]["open"]
assert d["runs"]==48
put(65,55,"HUGINN   /   R32 CONFIRMATION   /   9 RESIDENT SLOTS   /   20 GB/s HOST ISSUE LIMIT",23,teal,True)
put(65,118,"Does pausing KV reconstruction free slots sooner?",50,ink,True)
put(65,180,"The same two queues of 48 users, each run in both orders. All policies upload identical payloads.",28,gray)
modes=[("serial","Original pipeline"),("open","No quota"),("fixed8","8 groups"),("fixed12","12 groups"),
       ("due","Deadline"),("stop","Predicted stop"),("permuted","Shuffled depths"),("depth","Actual depths")]
for x,label,a in [(65,"Policy","lm"),(403,"On-time requests / s","lm"),(973,"All on time","rm"),
                  (1210,"Root ready, ms","rm"),(1470,"First P95, ms","rm"),(1730,"End P95, ms","rm")]:
    put(x,259,label,23,gray,True,a)
mx=max(v["rate"] for v in g["summary"].values())
for i,(k,label) in enumerate(modes):
    s=g["summary"][k]
    y=317+59*i
    focus=k in ("open","depth")
    color=teal if k=="depth" else blue if k=="open" else muted
    if focus:
        draw.rectangle((48,y-27,1750,y+27),fill="#EDF7F5" if k=="depth" else "#EDF3F9")
    put(65,y,label,26,color if focus else ink,focus)
    draw.rectangle((405,y-13,405+320*s["rate"]/mx,y+13),fill=color)
    put(810,y,f'{s["rate"]:.3f}',23,ink,True,"rm")
    for x,num in zip((973,1210,1470,1730),(f'{s["hits"]}/{s["count"]}',f'{s["root_ready_ms"]:.1f}',
                     f'{s["first95"]:.0f}',f'{s["p95"]:.0f}'),strict=True):
        put(x,y,num,25,ink,focus,"rm")
draw.line((65,795,1732,795),fill=light,width=3)
put(65,848,"Actual depths vs. no quota",33,ink,True)
put(65,899,"Change in on-time requests per second",24,gray)
put(930,848,"From the final step to the next admission",32,ink,True)
put(930,899,f'{pair["n"]} paired observations with queued work in both runs',24,gray)
v=g["pairs"]["open"]["runs"]
mx=max(10,max(abs(r["rate"]) for r in v))
for i,row in enumerate(v):
    y=962+i*51
    name=("Forward","Reverse")[row["rep"]]
    put(65,y,f'Queue {row["batch"]}   /   {name}',23,ink)
    x=555
    length=row["rate"]*166/mx
    tone=teal if length>=0 else coral
    draw.rectangle((min(x,x+length),y-11,max(x,x+length),y+11),fill=tone)
    put(837,y,f'{row["rate"]:+.1f}%',24,tone,True,"rm")
draw.line((555,937,555,1141),fill=gray,width=2)
for i,(k,label) in enumerate([("start","Final step started"),("duration","Final step duration"),
                               ("finish","User finished"),("reuse","Next admission")]):
    y=962+i*51
    put(930,y,label,24,ink)
    put(1728,y,f'{pair[k]:+.2f} ms',26,teal if pair[k]<0 else coral,True,"rm")
put(65,1197,"Positive time changes indicate delay. Final-step averages use matched users only. Several users may leave together.",23,gray)
put(65,1251,"Deadlines start at 500 ms and increase by 100 ms per token. P95 covers new arrivals. Prefill and initial saves are excluded.",23,gray)
im.save(sys.stdout.buffer,format="PNG")
