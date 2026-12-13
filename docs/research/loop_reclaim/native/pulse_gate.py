"""One producer, one projection worker. Quotas renew only at graph decisions."""
from threading import Condition
from time import perf_counter


class Gate:
    def __init__(self):
        self.cv=Condition()
        self.trace=[]
        self.grants=[]
        self.seen=0
        self.blocked=0
        self.limited=0.
        self.left=-1
        self.allow=[]

    def begin(self,budget,allow):
        with self.cv:
            self.trace.append([perf_counter(),budget,allow,len(self.grants)])
            self.left=budget
            self.allow=allow
            self.cv.notify_all()

    def grant(self,j,b,a):
        with self.cv:
            def ready():
                return self.left!=0 or [j,b] in self.allow
            start=perf_counter()
            blocked=not ready()
            if blocked and not self.cv.wait_for(ready,timeout=3):
                raise TimeoutError("projection budget did not renew")
            if self.left>0:
                self.left-=1
            end=perf_counter()
            self.grants.append([j,b,a,len(self.trace)-1,start,end,blocked])
            self.limited+=(end-start)*blocked
            self.blocked+=blocked
