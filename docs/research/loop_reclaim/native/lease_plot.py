"""Render CPU-only evidence from the two arms of the matched n33 diagnostics."""
import json
import sys
from functools import lru_cache
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
primary=json.loads((root/"lease_report.json").read_text())["new"]
short=json.loads((root/"cover_report.json").read_text())
assert primary["batches"]==[89,90] and short["last"]==90 and short["runs"]==24
groups=short["summary"]
im=Image.new("RGB",(1740,1220),"white")
draw=ImageDraw.Draw(im)
ink="#132F42"
dim="#465D6B"
gray="#D6E2E8"
blue="#2D5D9F"
orange="#BC501D"
teal="#007568"


@lru_cache(None)
def font(size,bold):
    w="Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{w}.ttf",size)


def text(x,y,s,size=26,color=ink,bold=False,anchor="lm"):
    draw.text((x,y),str(s),font=font(size,bold),fill=color,anchor=anchor)


text(65,60,"When can a request lend its loop KV memory?",46,ink,True)
text(65,117,"Huginn-3.5B   /   32 loops in four bands   /   36 shared frames for up to 10 requests   /   BF16",27,dim)
draw.rounded_rectangle((62,165,1678,451),radius=14,fill="#F0F5F7")
text(92,211,"The same two positions are in flight",29,ink,True)
for b in range(4):
    text(708+169*b,212,f"Band {b}",24,dim,True,"mm")
for i,(s,n,desc) in enumerate([("3 outputs left",3,"One new input may start"),
                                ("2 outputs left",2,"Lend until a correction")]):
    y=284+i*74
    text(92,y,s,26,ink,True)
    text(293,y,"Depths [3, 2]",25,dim)
    for b in range(4):
        x=708+169*b
        c=teal if b<2 and n==2 else "#667B89" if b<2 else blue
        draw.rounded_rectangle((x-76,y-26,x+76,y+26),radius=7,fill=c)
        text(x,y,"Lend" if c==teal else "Keep" if b<2 else "Read",23,"white",True,"mm")
    text(1650,y,desc,25,teal if i else dim,bool(i),"rm")
text(92,416,"On rejection, the new position starts at depth zero. Its own history must be restored before it can advance.",23,dim)
text(65,509,"A    Actual uploads and completed sessions meeting every deadline",31,ink,True)
for x,s in [(65,"Policy"),(780,"Reloads"),(1042,"GB per run"),(1328,"Passes / 192"),(1665,"Passes per second")]:
    text(x,563,s,23,dim,True,"lm" if x==65 else "rm")
draw.line((65,586,1670,586),gray,2)
for i,(key,title,c) in enumerate([("rank9","9 lanes, matched load ordering",ink),
                                  ("pool","10 lanes, predictive replacement",blue),
                                  ("both","10 lanes, tail loans + finish priority",teal)]):
    y=622+48*i
    a=primary["summary"][key]
    text(65,y,title,25,c,True)
    for x,s in [(780,a["reloads"]),(1042,f'{a["uploads"]/1e9:.2f}'),
                (1328,a["hits"]),(1665,f'{a["rate"]:.3f}')]:
        text(x,y,s,25,c,True,"rm")
draw.line((65,765,1670,765),gray,2)
text(65,817,"B    Where new arrivals stall after starting work",31,ink,True)
for x,c,s in [(1010,blue,"Before token 1"),(1347,orange,"Between 1 and 2")]:
    draw.rectangle((x,804,x+25,829),fill=c)
    text(x+38,817,s,24,dim)
labels=[("both","Tail loans"),("cover","Tail loans, cover next output"),("pool","Predictive replacement")]
span=max(sum(groups[k]["stalls"]) for k,_ in labels)
for i,(key,s) in enumerate(labels):
    y=882+60*i
    text(65,y,s,25,ink,True)
    x=516
    a,b=groups[key]["stalls"]
    for n,c in [(a,blue),(b,orange)]:
        z=x+round(n*795/span)
        if n:
            draw.rectangle((x,y-16,z-1,y+16),fill=c)
        x=z
    text(1660,y,f"{a} + {b} = {a+b} steps",25,ink,True,"rm")
text(65,1086,"A uses the primary runs. B uses a separate six-policy rerun on the same histories, counting user-steps without a ready root.",23,dim)
text(65,1131,"Two arrival traces, each run in both orders. Each policy sees 160 new arrivals and 32 resident sessions across four runs.",23,dim)
text(65,1175,"Output i is due by 500 + 100 × (i − 1) ms. Initial prefill and snapshot preparation are excluded from timing.",23,dim)
im.save(sys.argv[2])
