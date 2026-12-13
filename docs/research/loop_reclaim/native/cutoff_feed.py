"""Choose pending host issues after each real pacing interval.

One worker and one CUDA upload stream. Every address is ordered even if an
owner has retired while an unused band was still waiting to be issued.
"""
from threading import Condition,Thread
from time import perf_counter,sleep

from cutoff_policy import Dispatch,Job
from eot_policy import Cache


class Physical(Cache):
    def __init__(self,mode,tx):
        assert mode=="blind9"
        super().__init__(mode)
        self.tx=tx
        self.completed=0

    def ready(self,active,done):
        # The parent assigns logical submission numbers on enqueue.
        # They must never be used as device-completion authority here.
        for key in self.loaded:
            if key[0]>=8 and key not in self.tx.ready_keys:
                self.loaded[key]=10**9
        for i in range(self.completed,done):
            key,_=self.tx.feed.sent[i]
            self.tx.ready_keys.add(key)
            if key in self.loaded:
                self.loaded[key]=i
        self.completed=done
        return super().ready(active,done)


class IssueThread:
    def __init__(self,policy,rate,tick,send):
        self.choose=Dispatch(policy,rate,tick)
        self.rate=rate
        self.send=send
        self.pending={}
        self.events=Condition()
        self.stop=False
        self.error=None
        self.offers=[]
        self.sent=[]
        self.log=[]
        self.steps=[]
        self.worker=Thread(target=self._work,daemon=True)
        self.worker.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError("issue thread failed") from self.error

    def offer(self,user,band,slot,data,amount,admission=None):
        with self.events:
            self.check()
            assert not self.stop
            if admission is not None:
                self.choose.admit(user,*admission)
            job=Job(user,band,slot,amount)
            self.choose.accept(job)
            now=perf_counter()
            self.offers.append([user,band,slot,now,amount])
            self.pending[job.key]=now,data
            self.events.notify_all()

    def _work(self):
        try:
            deadline=0.
            while True:
                # Drain a completed run without sleeping for an unused
                # final transaction. Reconsider every arrival before choice.
                with self.events:
                    self.events.wait_for(lambda:self.pending or self.stop)
                    if not self.pending:
                        return
                while (remaining:=deadline-perf_counter())>0:
                    sleep(remaining)
                with self.events:
                    decision=perf_counter()
                    job,index=self.choose.pop((decision-self.epoch)*1000)
                    offered,arg=self.pending.pop(job.key)
                    self.steps.append([decision,len(self.offers),index])
                start=perf_counter()
                size=self.send(job.user,job.band,job.slot,arg)
                stop=perf_counter()
                assert size==job.size
                deadline=start+size/(self.rate*1e9)
                with self.events:
                    self.log.append([offered,start,stop,size])
                    if job.band>=0:
                        self.sent.append((job.key,arg))
                    self.events.notify_all()
        except BaseException as e:
            with self.events:
                self.error=e
                self.events.notify_all()

    def ticket(self,i):
        with self.events:
            ok=self.events.wait_for(lambda:self.error or len(self.sent)>i,timeout=5)
            self.check()
            if not ok:
                raise TimeoutError("no next physical transfer")
            return self.sent[i][1]

    def finish(self):
        with self.events:
            self.stop=True
            self.events.notify_all()
        self.worker.join(timeout=10)
        self.check()
        if self.worker.is_alive():
            raise TimeoutError("could not drain remaining transfers")
        assert not self.pending and not self.choose.queue and len(self.log)==len(self.offers)
