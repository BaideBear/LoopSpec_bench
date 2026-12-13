"""Replay booking from copied state, separately from online scheduler code."""
from collections import deque
from pathlib import Path
import json
import sys

from audit_chain_runtime import audit as check_log,run as replay
from booking import ARMS


class Replay:
    def __init__(self,d,r):
        self.method="serial" if r["arm"]=="individual" else "sweep"
        self.d=d
        self.r=r
        self.plans=deque(r["plans"])

    def step(self,now,owners,q,p,done,win,masks,ops):
        d,r=self.d,self.r
        a,w=d["arrivals"],d["work"]
        c=d["cfg"]
        tick,bus=c["tick_ms"],c["copy_ms"]
        regular=[(i,j) for i,j,_ in ops if i<8]
        picks=[j for i,j,act in ops if act=="select"]
        opening=[i for i,j in enumerate(owners)
                 if done[j]==w[j] and (masks[i]==15 or any(h==i for h,_ in regular))]
        assert [i for i,j in regular]==opening[:len(q)]
        if not q:
            assert not ops and win is None
            return [],None
        mode=r["arm"]
        assert not r["displaced"]
        when=[]
        for j in owners:
            left=w[j]-done[j]
            when.append(now if not left else now+(left+3-p[j][0])*tick)
        when.sort()
        for i in range(1,8):
            when[i]=max(when[i],when[i-1]+bus)

        def cutoff(j,k):
            depth=p[j][k] if k<len(p[j]) else 0
            if any(t>a[j]+500+100*h for h,t in enumerate(r["times"][j][:done[j]])):
                return -1.
            return a[j]+500+100*(done[j]+k)-(4-depth)*tick-bus*(132-32*depth)/132

        def project(job=None,k=0):
            pending={j:cutoff(j,k if j==job else 0) for j in q}
            matched={}
            order=[]
            for slot in when:
                if not pending:
                    break
                old=[j for j in pending if slot-a[j]>=1250]
                timely=[j for j,limit in pending.items() if limit>=slot]
                if old or not timely:
                    b=min(old or pending,key=lambda j:(a[j],j))
                else:
                    b=min(timely,key=lambda j:(pending[j],j))
                order.append(b)
                if slot<=pending.pop(b):
                    matched[b]=slot
            return order,matched

        order,base=project()
        assert [j for _,j in regular]==order[:len(regular)]
        choices={}
        if (not opening and win is None and masks==[15]*8 and mode!="slots"
            and all(now-a[j]<1250 for j in q)):
            for j in q:
                assert not done[j]
                for k,d0 in enumerate(p[j][:1 if mode in ("limited","nearest") else 3],1):
                    finish=now+(4-d0)*(tick+max(tick,36*bus/132))
                    if finish>a[j]+500:
                        continue
                    _,after=project(j,k)
                    if mode=="nearest":
                        score=(a[j],j)
                    elif mode=="eager":
                        score=(a[j],-k,j)
                    elif len(after)>len(base) and after.get(j,-1)>=finish:
                        score=(-len(after),k,after[j],a[j],j)
                    else:
                        continue
                    choices[score]=dict(at=now,job=j,count=k,latest=cutoff(j,k),
                                        before=len(base),after=len(after),finish=finish,opening=after.get(j))
        if not choices:
            assert not picks
            return order,None
        choice=choices[min(choices)]
        assert picks==[choice["job"]] and self.plans and self.plans.popleft()==choice
        return order,choice


def run(d,r):
    if r["arm"]=="one":
        assert "plans" not in r
        return replay(d,r)
    controller=Replay(d,r)
    v=replay(d,r,controller)
    assert not controller.plans and len(r["plans"])==len(v["detail"])
    for choice in r["plans"]:
        data=v["detail"][choice["job"]]
        assert data["at"]==choice["at"] and data["early"]<=choice["count"]
    return v


def audit(path):
    return check_log(path,ARMS,run,("booking.py","booking_bench.py","booking_runtime.py"))


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
