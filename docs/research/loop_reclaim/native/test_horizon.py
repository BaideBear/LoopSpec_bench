"""n33 CPU tests for six input banks, row ownership, and future arrivals."""
from collections import Counter
from copy import deepcopy
import unittest

from frontier import Node,Stream,step
from horizon import arrivals
from horizon_report import ARMS
from test_traffic import Clock,FakePool,SlowerSteps
from traffic import checkpoints,profile,serve,setup


class Horizon(unittest.TestCase):
    def test_schedule(self):
        for seed in (121,122):
            plans=[arrivals(seed,48,8,d) for d in (4000,5000,6400)]
            for u,t in zip(plans,(4000,5000,6400)):
                self.assertEqual(u[:8],[0]*8)
                self.assertEqual(len(u),48)
                self.assertEqual(u[-1],t)
                self.assertEqual(u,sorted(u))
            for x,y,z in zip(*plans):
                self.assertLessEqual(abs(1.25*x-y),1.125)
                self.assertLessEqual(abs(1.6*x-z),1.31)

    def test_six_banks(self):
        for seed,err in ((121,0),(122,5)):
            cfg=dict(n=24,cap=8,initial=8,hot=2,backed=True,tick_ms=40,
                     copy_ms=200/3,warm=12,seed=seed,stagger=True,committed=10)
            stops,drop=checkpoints(cfg)
            prompts=[[i+11] for i in range(48)]
            e=SlowerSteps(8,prompts,[60]*48,err,Clock())
            e.reset_stats()
            banks={}
            streams=[Stream(j%8,60,[Node(p[0])]) for j,p in enumerate(prompts)]
            for offset in reversed(range(0,48,8)):
                e.bind({i:i+offset for i in range(8)})
                for k in range(12):
                    active=[streams[j] for j in range(offset,offset+8) if stops[j]>k]
                    if active:
                        step(e,active,[len(r.path) for r in active],Counter(),e.clock.read)
                for j in range(offset,offset+8):
                    banks[j]=deepcopy({p:v for (s,p),v in e.cache.items() if s==j%8})
            for j in drop:
                streams[j].path=[Node(streams[j].outputs[-1])]
            _,work=profile(seed,48,8,2,"fast")
            base=arrivals(seed,48,8,5000)
            # Retain every arrival up to the middle of the trace, then
            # shift the suffix by 1 s. A causal policy must have an identical
            # event prefix before the earliest changed arrival.
            shifted=base[:24]+[t+1000 for t in base[24:]]
            for arm in ARMS:
                traces=[]
                for timetable in (base,shifted):
                    engine=deepcopy(e)
                    tx=FakePool(engine,deepcopy(banks),cfg)
                    rs=setup(streams,work)
                    out=serve(engine,tx,rs,cfg,arm,timetable,engine.clock.read,engine.clock.sleep)
                    for j,r in enumerate(rs):
                        self.assertEqual(r.outputs,e.ref[j][:r.limit])
                        self.assertEqual(len(r.sent),work[j])
                        self.assertGreaterEqual(r.sent[0],timetable[j])
                    self.assertEqual(out["final"],tx.prefix)
                    traces.append([t for t in out["events"] if t[0]<base[24]])
                self.assertTrue(traces[0])
                self.assertEqual(traces[0],traces[1])


if __name__=="__main__":
    unittest.main()
