"""n33 CPU checks for interrupted chains, rejected candidates and slot reuse."""
from collections import Counter
from copy import deepcopy
import unittest

from frontier import Node,Stream,step
from horizon import arrivals
from suspend import MODES,serve,TRIGGER
from test_traffic import Clock,FakePool,SlowerSteps
from traffic import profile,setup


class FakeSuspend(FakePool):
    def reset(self):
        super().reset()
        self.in_buffer=None
        self.held=[]
        self.restored=[]

    def park(self,i,j,r):
        assert self.in_buffer is None and r.idx==i and r.depths()[0]==3
        assert self.prefix[i]==j and self.masks()==[15]*8
        self.in_buffer=j
        self.held.append(j)
        self.e.bind({8:j})
        for (slot,p),v in list(self.e.cache.items()):
            if slot==i:
                self.e.cache[8,p]=deepcopy(v)

    def admit(self,i,a,j,r,order):
        assert self.in_buffer==j and self.prefix[i]==a and r.idx==i
        self.restored.append(j)
        self.banks[j]={p:deepcopy(v) for (slot,p),v in self.e.cache.items() if slot==8}
        self.in_buffer=None
        self.switch(i,a,j,Stream(i,0,[]),r,order)

    def extra(self):
        assert self.in_buffer is None and self.held==self.restored
        return dict(parked=self.held)


class Check(unittest.TestCase):
    def test_online(self):
        hits=Counter()
        for seed,error in ((129,0),(130,9),(131,6)):
            n=24
            cfg=dict(cap=8,initial=8,hot=2,tick_ms=40,copy_ms=50,backed=False)
            prompts=[[100+j] for j in range(n)]
            e=SlowerSteps(8,prompts,[60]*n,error,Clock())
            e.reset_stats()
            rs=[Stream(j%8,60,[Node(p[0])]) for j,p in enumerate(prompts)]
            banks={}
            for start in reversed(range(0,n,8)):
                e.bind({i:start+i for i in range(8)})
                batch=rs[start:start+8]
                for _ in range(12):
                    step(e,batch,[len(r.path) for r in batch],Counter(),e.clock.read)
                for j in range(start,start+8):
                    rs[j].path=[Node(rs[j].outputs[-1])]
                    banks[j]=deepcopy({p:v for (i,p),v in e.cache.items() if i==j%8})
            _,work=profile(seed,n,8,2,"fast")
            at=arrivals(seed,n,8,1800)
            for mode in MODES:
                starts=[]
                for plan in (at,at[:16]+[a+750 for a in at[16:]]):
                    m=deepcopy(e)
                    tx=FakeSuspend(m,deepcopy(banks),cfg)
                    state=setup(rs,work)
                    out=serve(m,tx,state,cfg,mode,plan,m.clock.read,m.clock.sleep)
                    starts.append([x for x in out["events"] if x[0]<at[16]])
                    self.assertEqual(tx.prefix,out["final"])
                    self.assertEqual(len(set(tx.held)),len(tx.held))
                    for j,r in enumerate(state):
                        self.assertEqual(r.outputs,e.ref[j][:r.limit])
                        self.assertEqual(len(r.sent),work[j])
                        self.assertGreaterEqual(r.sent[0],plan[j])
                    owner=list(range(8))
                    guest=None
                    for now,changes,_,_,masks,rows,end in out["events"]:
                        for i,j,what in changes:
                            if what in ("park","swap"):
                                self.assertIsNone(guest)
                                guest=owner[i]
                                self.assertGreaterEqual(guest,2)
                                hits[what]+=1
                            if what in ("recover","admit"):
                                self.assertEqual(j,guest)
                                guest=None
                            owner[i]=j
                        self.assertLessEqual(sum(k for _,_,k in rows),32)
                        for i,p,k in rows:
                            if i==8:
                                self.assertEqual((p[0],k),(3,1))
                                self.assertIn(guest,tx.held)
                                self.assertIn(end,state[guest].sent)
                                hits[mode]+=1
                                if mode.endswith("bridge"):
                                    prev=max(t for t in state[guest].sent if t<=now)
                                    self.assertGreaterEqual(now-prev,TRIGGER)
                    self.assertIsNone(guest)
                self.assertEqual(*starts)
        for k in ("immediate","bridge","pick_bridge","park","swap"):
            self.assertGreater(hits[k],0,(k,hits))
        for k in ("whole","path","retain","pick_retain"):
            self.assertEqual(hits[k],0)


if __name__=="__main__":
    unittest.main()
