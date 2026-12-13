"""CPU traces with exact private-layer provenance. Run only on the cluster."""
from collections import Counter
from copy import deepcopy
import unittest

from frontier import Node,Stream,step
from test_traffic import Clock,FakePool,SlowerSteps
from traffic import setup,profile
from horizon import arrivals
from window import MODES,serve


class FakeWindow(FakePool):
    def reset(self):
        super().reset()
        self.in_buffer=None
        self.issued=[]
        self.band=None

    def load_band(self,j,r,first):
        assert r.idx==8 and self.in_buffer==(None if first else j)
        if first:
            self.e.bind({8:j})
            for pos,v in self.banks[j].items():
                self.e.cache[8,pos]=deepcopy(v)
        self.in_buffer=j
        self.done=self.prepared=max(self.done,self.e.clock.read())+.017
        self.issued.append((j,r.depths()[0],first))
        self.e.window=r.depths()[0]

    def available(self):
        return self.in_buffer is not None and self.prepared<=self.e.clock.read()

    def evict(self,j,r):
        assert self.in_buffer==j and r.idx==8 and r.sent
        self.banks[j]={p:deepcopy(v) for (slot,p),v in self.e.cache.items() if slot==8}
        self.in_buffer=None
        self.done=max(self.done,self.e.clock.read())+.002

    def admit(self,i,a,j,r,order):
        assert self.in_buffer==j and self.prefix[i]==a and r.idx==i
        self.banks[j]={p:deepcopy(v) for (slot,p),v in self.e.cache.items() if slot==8}
        self.in_buffer=None
        self.switch(i,a,j,Stream(i,0,[]),r,order)

    def extra(self):
        assert self.in_buffer is None
        return dict(issued=self.issued)


class Test(unittest.TestCase):
    def test_advance(self):
        stats=Counter()
        for seed,error in ((127,0),(128,8),(131,6),(132,4)):
            n=48
            cfg=dict(initial=8,cap=8,hot=2,backed=True,copy_ms=200/3,tick_ms=40)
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
                    if j>=8 and (seed==132 or j%4==0):
                        rs[j].path=[Node(rs[j].outputs[-1])]
                    banks[j]=deepcopy({p:v for (i,p),v in e.cache.items() if i==j%8})
            _,work=profile(seed,n,8,2,"fast")
            at=arrivals(seed,n,8,4000)
            for mode in MODES:
                starts=[]
                for plan in (at,at[:26]+[a+1000 for a in at[26:]]):
                    m=deepcopy(e)
                    tx=FakeWindow(m,deepcopy(banks),cfg)
                    state=setup(rs,work)
                    out=serve(m,tx,state,cfg,mode,plan,m.clock.read,m.clock.sleep)
                    starts.append([x for x in out["events"] if x[0]<at[26]])
                    self.assertEqual(out["final"],tx.prefix)
                    for j,r in enumerate(state):
                        self.assertEqual(r.outputs,e.ref[j][:r.limit])
                        self.assertEqual(len(r.sent),work[j])
                        self.assertGreaterEqual(r.sent[0],plan[j])
                    counts=Counter()
                    issued=iter(out["issued"])
                    guest=None
                    for now,changes,_,_,masks,rows,end in out["events"]:
                        for i,j,act in changes:
                            if i==8:
                                b,d,first=next(issued)
                                self.assertEqual((b,first),(j,act=="select"))
                                if not first:
                                    self.assertEqual(guest,j)
                                guest=j
                            elif act=="promote":
                                self.assertEqual(guest,j)
                                guest=None
                        self.assertLessEqual(sum(k for _,_,k in rows),32)
                        for i,p,k in rows:
                            if i==8:
                                self.assertEqual((p[0],k),(d,1))
                                stats[d]+=1
                                if end in state[guest].sent:
                                    counts[guest]+=1
                    self.assertIsNone(guest)
                    self.assertIsNone(next(issued,None))
                    self.assertLessEqual(max(counts.values(),default=0),1 if mode=="first" else 3)
                    self.assertEqual(out["stats"].get("early",0),sum(counts.values()))
                    stats["follow"]+=sum(k>1 for k in counts.values())
                    stats["evictions"]+=out["stats"].get("rotations",0)
                self.assertEqual(*starts)
        for idx in (0,1,2,3,"follow","evictions"):
            self.assertGreater(stats[idx],0,(idx,stats))


if __name__=="__main__":
    unittest.main()
