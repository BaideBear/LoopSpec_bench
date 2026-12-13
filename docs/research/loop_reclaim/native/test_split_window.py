"""Verify the issue order and compare no-lookahead, guaranteed and speculative loads."""
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import split_window as m


class Stream:
    def __init__(self):
        self.time=0

    def wait_event(self,e):
        self.time=max(self.time,e.time)


class ClockEvent:
    def __init__(self,enable_timing):
        assert enable_timing
    def record(self):
        self.time=clock.current.time


class Clock:
    def __init__(self):
        self.main=Stream()
        self.current=self.main
    def current_stream(self):
        return self.current
    def stream(self,s):
        self.selected=s
        return self
    def __enter__(self):
        self.current=self.selected
    def __exit__(self,*_):
        self.current=self.main
    Event=ClockEvent


class Memory:
    def __init__(self):
        self.log=[]
    def __getitem__(self,key):
        self.key=key
        return self
    def copy_(self,x,non_blocking):
        assert non_blocking
        self.log.append((self.key.start,self.key.stop,x.key.start,x.key.stop))
        clock.current.time+=5


class Test(unittest.TestCase):
    def test_destinations(self):
        for n in range(1,5):
            for path in combinations(range(4),n):
                p=path[::-1]
                for mode in m.POLICY:
                    step=m.target(mode,p[0],p,0)
                    if p[0]<3:
                        self.assertEqual(step,p[0]+1)
                    elif mode in ("predict_guarded","predict24") and n>1:
                        self.assertEqual(step,p[1])
                    else:
                        self.assertIsNone(step)
                    if p[0]==3:
                        self.assertIsNone(m.target(mode,p[0],p,2))

    def test_streams(self):
        global clock
        clock=Clock()
        gpu=Memory()
        e=SimpleNamespace(n=8,window=0,att=SimpleNamespace(storage=[gpu]),calls={"head":0})
        pool=m.SplitPool.__new__(m.SplitPool)
        pool.e=e
        pool.load=Stream()
        pool.active=True
        pool.in_buffer=15
        pool.history=lambda j:([Memory()],7)
        pool.mode="predict_guarded"
        pool.partial_copy=None
        pool.consumed=[]
        pool.waves=[]
        pool.active_ref=SimpleNamespace(idx=8,depths=lambda:[e.window],sent=[])
        with patch.object(m.torch,"cuda",clock):
            for d in range(4):
                self.assertEqual(e.window,d)
                for h in (0,1):
                    pool.before(h)
                    clock.main.time+=3
                    pool.after(h)
                e.calls["head"]+=1
        self.assertEqual(len(pool.waves),3)
        self.assertEqual(len(pool.consumed),6)
        self.assertTrue(any(a.time<b.time for _,_,_,a,b in pool.consumed))
        for wave,t,h,a,b in pool.consumed:
            release,begin,end=pool.waves[wave][-1][h]
            self.assertLessEqual(release.time,begin.time)
            self.assertLessEqual(end.time,b.time)
        for i,(dst,y,src,x) in enumerate(gpu.log):
            self.assertEqual((dst,y-dst),(132*8+16*(i%2),16))
            self.assertEqual((src,x-src),(132*7+34+16*i,16))


if __name__=="__main__":
    unittest.main()
