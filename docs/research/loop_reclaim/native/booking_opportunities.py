"""Count non-exclusive opportunities on earlier traces, never a speed estimate."""
from collections import Counter
import json
import sys
from pathlib import Path
from booking import schedule


def scan(root):
    for n in range(75,78):
        d=json.loads((root/f"traffic{n}.json").read_text())
        for r in d["runs"]:
            if r["arm"]!="one":
                continue
            owners=list(range(8))
            scratch=None
            used=set(owners)
            by={}
            freq=Counter()
            for now,ops,_,_,masks,rows,end in r["events"]:
                if (masks==[15]*8 and scratch is None and not any(i<8 for i,_,_ in ops)
                    and sum(i<8 for i,_,_ in rows)==8):
                    residents=[(sum(t>now for t in r["times"][owners[i]]),p[0]) for i,p,_ in rows if i<8]
                    q={j:(a,d["initial"][j],[]) for j,a in enumerate(d["arrivals"]) if a<=now and j not in used}
                    if q:
                        freq["ticks"]+=1
                        for name in ("nearest","limited","joint","eager"):
                            _,opt=schedule(now,residents,q,d["cfg"],name,True)
                            if opt:
                                k=opt["count"]
                                by.setdefault((name,k),set()).add(opt["job"])
                                freq[name,k]+=1
                for i,j,act in ops:
                    used.add(j)
                    if i==8:
                        scratch=j
                    else:
                        owners[i]=j
                        if j==scratch:
                            scratch=None
            print(n,r["rep"],freq["ticks"],sorted((m,k,len(u),freq[m,k]) for (m,k),u in by.items()))


if __name__=="__main__":
    scan(Path(sys.argv[1]))
