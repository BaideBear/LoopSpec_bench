"""Audit true four-loop read completion, reuse, waits, and discarded predictions."""
from collections import Counter,deque


class Transfers:
    def __init__(self,r):
        self.name=r["strategy"]
        self.waves=deque(enumerate(r["waves"]))
        self.reads=deque(r["consumed"])
        self.pending=None
        self.details=[]
        self.use=Counter()
        self.wait=0.
        self.hidden=0.
        self.upload=0.
        self.heads=r["heads"]
        self.total=r["ms"]

    def retire(self,how,band,when):
        if self.pending is not None:
            i=self.pending
            row=self.details[i]
            assert row["new"]==band and row["done"]<=when
            row["use"]=how
            self.use[how]+=1
            self.pending=None

    def acquire(self,j,band,step,now,end):
        i=self.pending
        assert i is not None
        row=self.details[i]
        assert row["id"]==j and row["new"]==band and step>row["step"]
        for h in (0,1):
            k,t,u,start,entered=self.reads.popleft()
            assert (k,t,u)==(i,step,h)
            assert now-2<=start<=entered<=end+2 and entered>=row["ready"][h]
            self.wait+=entered-start
        self.retire("checked",band,entered)

    def after(self,j,p,completed,tick,now,end,unit):
        if not self.name.startswith(("lead","predict")):
            return None
        old=p[0]
        if old<3:
            future=old+1
        elif self.name.startswith("predict") and completed<3 and len(p)>1:
            future=p[1]
        else:
            return None
        i,(b,d,k,t,pieces,n)=self.waves.popleft()
        assert (b,d,k,t,n)==(j,old,future,tick,32*unit)
        assert self.pending is None and len(pieces)==2 and len(self.details)==i
        (a,start,first),(b2,next_start,last)=pieces
        assert now-2<=a<=b2<=end+2 and b2<=self.heads[tick]+2
        assert a<=start<=first<=next_start<=last<=self.total+2 and b2<=next_start
        # Bound the first DMA overlap by the interval between core graph
        # completions. This is a timeline overlap, not GPU utilization.
        overlap=max(0.,min(first,b2)-start)
        self.hidden+=overlap
        self.upload+=first-start
        self.details.append(dict(id=j,old=old,new=future,step=tick,ready=[first,last],
                                 done=last,overlap=overlap,first_ms=first-start))
        self.pending=i
        return future,last

    def report(self):
        assert self.pending is None and not self.reads and not self.waves
        assert sum(self.use.values())==len(self.details)
        return dict(waves=len(self.details),uses=dict(self.use),half_ms=self.upload,
                    overlap_ms=self.hidden,wait_ms=self.wait,parts=self.details)
