"""Cluster CPU: dirty slots, real scheduling, simulated asynchronous copies."""
from copy import deepcopy
from collections import Counter
from itertools import product
import unittest
from frontier import Stream,Node,step
from rotation import DONATE,STARTS,MODES,POLICIES,setup,rotate
from test_stream import Clock,Machine


class Fake:
    def __init__(self,e,banks,m):
        self.e=e
        self.m=m
        self.banks=banks
        self.active=list(range(m))

    def reset(self):
        self.early={}
        self.events=[[] for _ in range(self.m)]
        self.done=self.e.clock.read()

    def masks(self):
        return [sum(1<<k for k,when in row if when<=self.e.clock.read())
                if row else 15 for row in self.events]

    def offer(self,i,t,bands):
        assert self.masks()[i]==15
        self.early[i]=(t,bands)

    def exchange(self,changes,old,new,seq):
        for (i,t,*_),r,s in zip(changes,old,new):
            assert self.masks()[i]==15
            before=self.active[i]
            after=i+self.e.n*(t%2)
            assert before!=after and self.e.owner[i]==before
            self.banks[before]=deepcopy({k:v for k,v in self.e.cache.items() if k[0]==i})
            self.e.cache.update(self.banks[after])
            for j,d in enumerate(s.depths()):
                p=(i,1+len(s.outputs)+j)
                if d:
                    assert self.e.cache[p][2]==d*2
                else:
                    self.e.cache[p]=[-1,-1,-1,False]
            self.active[i]=after
            self.e.bind({i:after})
            nxt,moved=self.early.pop(i,(t,[]))
            assert nxt==t
            self.events[i]=[(k,self.e.clock.read()) for k in moved]
        for i,k in seq:
            if any(k==band for band,_ in self.events[i]):
                continue
            self.done=max(self.e.clock.read(),self.done)+.0013
            self.events[i].append((k,self.done))

    def wait(self):
        t=self.e.clock.read()
        self.e.clock.sleep(min(w for row in self.events for k,w in row if w>t)-t+1e-8)

    def finish(self):
        assert not self.early
        assert all(x==15 for x in self.masks())

    def results(self):
        return []


class Checks(unittest.TestCase):
    def test_swaps(self):
        for seed in range(6):
            n,m=6,1+seed%5
            clock=Clock()
            inputs=[[i+7] for i in range(n+m)]
            e=Machine(n,inputs,[64]*(n+m),[0,1,3,11,6,7][seed],clock)
            e.reset_stats()
            streams=[Stream(i%n,64,[Node(x[0])]) for i,x in enumerate(inputs)]
            store={}
            for start,count in ((n,m),(0,n)):
                e.bind({i:start+i for i in range(count)})
                rs=streams[start:start+count]
                for _ in range(10):
                    step(e,rs,[len(r.path) for r in rs],Counter(),clock.read)
                for i in range(count):
                    store[start+i]=deepcopy({k:v for k,v in e.cache.items() if k[0]==i})
            for mode in MODES:
                cases=[(p,o,"") for p,o in product(POLICIES,STARTS)]
                if mode=="chain":
                    cases.extend((p,"paced",d) for p,d in product(("head2","descending"),DONATE))
                for method,opening,donation in cases:
                    eng,banks=deepcopy((e,store))
                    tx=Fake(eng,banks,m)
                    q=(4 if opening=="eager" else 5)+seed%3
                    trial=setup(streams,n,m,q,3,mode)
                    row=rotate(eng,tx,trial,m,q,3,mode,method,
                               opening=opening,donate=donation,group=bool(seed%2) and opening=='eager',timer=eng.clock.read)
                    for i,r in enumerate(trial):
                        self.assertEqual(r.outputs,e.ref[i][:r.limit])
                        self.assertEqual(len(r.sent),3*q*(2 if m<=i<n else 1))
                    self.assertEqual(sum(len(w[1]) for w in row["switches"]),(1 if opening=="finish" else 6)*m)


if __name__=="__main__":
    unittest.main()
