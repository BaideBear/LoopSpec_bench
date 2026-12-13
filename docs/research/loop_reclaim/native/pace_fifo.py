"""Pace actual host submissions in FIFO order. The graph thread never sleeps for a copy budget."""
from queue import Queue
from threading import Event,Thread
from time import perf_counter,sleep


class Ticket:
    def __init__(self):
        self.sent=Event()
        self.event=None

    def publish(self,event):
        self.event=event
        self.sent.set()

    def query(self):
        return self.sent.is_set() and self.event.query()

    def synchronize(self):
        if not self.sent.wait(5):
            raise TimeoutError("feeder did not publish completion")
        self.event.synchronize()


class Feeder:
    def __init__(self,rate,send,clock=perf_counter,delay=sleep):
        assert rate>=0
        self.rate=rate
        self.send=send
        self.clock=clock
        self.delay=delay
        self.log=[]
        self.queue=Queue()
        self.error=None
        self.worker=Thread(target=self._loop,daemon=True)
        self.worker.start()

    def put(self,*args):
        self.check()
        self.queue.put((self.clock(),args))

    def check(self):
        if self.error is not None:
            raise RuntimeError("upload worker failed") from self.error

    def finish(self):
        self.queue.put(None)
        self.worker.join(10)
        assert not self.worker.is_alive()
        self.check()

    def _loop(self):
        try:
            deadline=0.
            while (item:=self.queue.get()) is not None:
                offered,args=item
                start=self.clock()
                while start<deadline:
                    self.delay(deadline-start)
                    start=self.clock()
                size=self.send(*args)
                assert size>0
                self.log.append([offered,start,self.clock(),size])
                # Allow the first transaction immediately, no idle credit.
                # Charge the whole previous transaction even if the FIFO
                # empties before the next transaction arrives.
                if self.rate:
                    deadline=start+size/(self.rate*1e9)
        except BaseException as exc:
            self.error=exc


def plan(n):
    assert n in (95,96)
    modes=["nine","last","seal","free"]
    caps=[0,20,32]
    # Interleave rates across methods. Reverse the full order on repeat.
    pairs=[(modes[(i+(n-95)*2)%4],caps[(i+r+n-95)%3]) for r in range(3) for i in range(4)]
    assert len(set(pairs))==12
    return [f"{m}.{b}" for m,b in pairs]
