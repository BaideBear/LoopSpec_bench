"""Reconstruct the mandatory gate observations from independent event records."""
from collections import deque
from split_events import Transfers

CHECK={"predict_first":0,"predict_both":1,"predict_idle_first":0,"predict_idle_both":1}


class GateTransfers(Transfers):
    def __init__(self,r):
        super().__init__(r)
        self.checks=deque(r["gate_checks"])
        self.avoided=deque(r["avoided"])
        self.n_check=len(self.checks)
        self.n_avoided=len(self.avoided)
        self.delays=[]

    def observe(self,masks,rows,tick,now,end,win):
        self.masks=masks
        if self.name not in CHECK or self.pending is None:
            return
        row=self.details[self.pending]
        assert win==row["id"]
        width=sum(k for i,p,k in rows if i!=8)
        if width==32:
            return
        assert self.checks
        index,t,h,issued,seen=self.checks.popleft()
        assert (index,t,h)==(self.pending,tick,CHECK[self.name])
        assert type(issued) is bool and issued==any(i==8 for i,p,k in rows)
        # Record occurs after query. A negative query can turn positive
        # between the host observation and the timestamp on the device.
        assert now-2<=seen<=end+2
        if issued:
            assert row["ready"][h]<=seen+0.01
        else:
            assert row["ready"][h]>=now-2
            self.delays.append(dict(index=index,tick=tick,id=win,width=width,
                                    remaining_ms=row["ready"][h]-now,full_busy=masks.count(15)<8))

    def after(self,j,p,completed,tick,now,end,unit):
        if (self.name.startswith("predict_idle_") and p[0]==3 and completed<3
                and len(p)>1 and self.masks.count(15)<8):
            assert self.avoided and self.avoided.popleft()==[j,tick,p[1],self.masks]
            return None
        return super().after(j,p,completed,tick,now,end,unit)

    def report(self):
        assert not self.checks and not self.avoided
        if self.name in CHECK:
            assert self.n_check==self.use.get("checked",0)+len(self.delays)
        for x in self.delays:
            x["eventual_use"]=self.details[x["index"]]["use"]
        return dict(**super().report(),checks=self.n_check,avoided=self.n_avoided,delays=self.delays)
