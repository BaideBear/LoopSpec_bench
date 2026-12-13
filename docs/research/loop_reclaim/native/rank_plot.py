"""Render measured CPU packet sizes on n33. Do not extrapolate latency."""
import json
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

im=Image.new("RGB",(1700,1160),"white")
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



from statistics import mean
from rank_codec import N

root=Path(sys.argv[1])
data=json.loads((root/"rank_order.json").read_text())
rows=data["rows"]
assert len(rows)==288
put(65,54,"HUGINN   /   32 RECURRENCES   /   EXACT BF16   /   3 SAMPLED HISTORIES",22,teal,True)
put(65,119,"The last eight loops are cheaper to transfer",51,ink,True)
put(65,180,"Measured payload per hidden coordinate. One coordinate stores a K and V pair or one projection input.",26,gray)
colors=[muted,blue,teal,gold]
labels=["Exponent-coded KV","Random loop order, KV","Adjacent loops, KV","Adjacent loops, input"]
for x,c,s in zip((65,461,900,1270),colors,labels,strict=True):
    draw.rectangle((x,239,x+23,262),fill=c)
    put(x+38,250,s,24,ink,True)
left=300
unit=51
for ix in range(0,25,4):
    x=left+ix*unit
    draw.line((x,320,x,931),fill=light,width=2)
    put(x,959,f"{ix}",22,gray,False,"mm")
for band in range(4):
    kv=[r for r in rows if r["band"]==band and r["kind"]!="input"]
    inp=[r for r in rows if r["band"]==band and r["kind"]=="input"]
    assert len(kv)==48 and len(inp)==24
    def size(items,i):
        return mean(min(x["generic"],x["sizes"][i]) for x in items)*8/N
    vals=[mean(r["generic"] for r in kv)*16/N,
          2*mean(size(kv,i) for i in range(2,10)),2*size(kv,0),size(inp,0)]
    y=340+band*157
    put(65,y+51,f"Loops {1+8*band}–{8+8*band}",27,ink,True)
    for i,(v,c) in enumerate(zip(vals,colors,strict=True)):
        top=y+32*i
        end=left+unit*v
        draw.rectangle((left,top-10,end,top+10),fill=c)
        put(end+14,top,f"{v:.2f}",21,ink,i==2)
x=left+16*unit
for y in range(314,930,13):
    draw.line((x,y,x,y+6),fill=coral,width=3)
put(x,301,"Raw input, 16 bits",22,coral,True,"mm")
put(1620,959,"bits",22,gray,True,"rm")
put(65,1033,"Each loop predictor can fall back to the exponent code. Random order averages eight fixed permutations.",24,gray)
put(65,1081,"Headers, anchors, exception bytes and padding are included. No GPU decoding or service speedup is measured here.",24,gray)
im.save(sys.stdout.buffer,format="PNG")
