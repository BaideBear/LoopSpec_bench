"""Draw measured deadline coverage on n33, without extrapolating steady state."""
from functools import lru_cache
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont
from issue_report import BASE,MAIN,report as short_queue
from issue_horizon_report import report as long_queue

root=Path(sys.argv[1])
a=short_queue(root,60)
b=long_queue(root,62)
assert json.loads(json.dumps(a))==json.loads((root/"issue_report.json").read_text())
assert json.loads(json.dumps(b))==json.loads((root/"issue_horizon_report.json").read_text())
navy="#102E48"
muted="#4B6477"
gray="#8198AB"
grid="#D9E4EC"
green="#006D62"
blue="#325F9D"
white="#FFFFFF"
im=Image.new("RGB",(1880,1150),white)
p=ImageDraw.Draw(im)


@lru_cache(None)
def font(size,bold):
    name="Bold" if bold else "Regular"
    return ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-"+name+".ttf",size)


def text(x,y,line,h=24,c=navy,strong=False,anchor="lm"):
    p.text((x,y),line,font=font(h,strong),fill=c,anchor=anchor)


def panel(y,title,cohorts,policies,denom,key):
    text(54,y,title,35,navy,True)
    for col,(label,cohort) in enumerate(cohorts):
        left=435+711*col
        width=549
        text(left,y+61,label,26,navy,True)
        for tick in range(0,101,25):
            xx=left+round(width*tick/100)
            p.line((xx,y+135,xx,y+370),fill=grid,width=2)
            text(xx,y+109,str(tick)+"%",19,muted,False,"mm")
        for i,(k,name,c) in enumerate(policies):
            line=y+162+i*60
            if not col:
                text(59,line,name,26,c if c!=gray else navy,k==MAIN)
            count=key(cohort[k])
            assert 0<=count<=denom
            end=left+round(width*count/denom)
            p.rectangle([left,line-13,left+width,line+13],fill="#EDF2F6")
            if count:
                p.rectangle([left,line-13,end,line+13],fill=c)
            text(left+width+19,line,f"{count}/{denom}",25,c if c!=gray else navy,k==MAIN)


text(54,59,"Verifying an output before a full slot becomes available",47,navy,True)
text(56,117,"Huginn-3.5B    /    8 full slots    /    Verified at loop 32    /    First output within 500 ms and every later gap within 750 ms",24,muted)
p.line((54,161,1824,161),fill=grid,width=2)
panel(209,"A    When should the prefetched request run?",
      [("Selected conflicts (57–58)",a["selected"]["arms"]),("Other known inputs (59–60)",a["previous_holdout"]["arms"])],
      [("ticket","Queue priority only",gray),("on_admit","Wait on conflict",gray),
       ("next_graph","Defer one step on conflict",blue),(MAIN,"Verify as soon as ready",green)],64,lambda s:s["new_passed"])
p.line((54,620,1824,620),fill=grid,width=2)
panel(668,"B    Does it help on fresh inputs with 40 arrivals in four seconds?",
      [(f'Seed {n+66} ({n})',b["cases"][n]["arms"]) for n in (61,62)],
      [(BASE[0],"Ordinary admission",gray),("prefetch","Single prefetch",gray),
       (BASE[1],"Short loan",blue),(MAIN,"Verify as soon as ready",green)],80,lambda s:s["new_passed"])
p.line((54,1065,1824,1065),fill=grid,width=2)
text(56,1107,"Bars show the share of arriving requests meeting both limits. Counts include two timing runs per input. The eight initial residents are excluded.",23,muted)
im.save(root/"issue_coverage.png")
