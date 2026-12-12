"""CPU semantics on n33. Interleaved transfers, pausing, and dirty slots."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import random
import unittest
from frontier import Stream,Node,step,order,need,runnable,resume,POLICIES
from test_stream import Machine,Clock


class Sim:
    def __init__(self,clock,n):
        self.clock=clock
        self.n=n
        self.start=clock.read()
    def completed(self):
        return min(self.n,int((self.clock.read()-self.start)*130))
    def wait(self,j):
        if self.completed()<=j:
            self.clock.sleep(self.start+(j+1)/130-self.clock.read()+1e-7)


class Tests(unittest.TestCase):
    def test_bands(self):
        for n in range(1,5):
            for ds in combinations(range(4),n):
                path=list(reversed(ds))
                groups=need(path)
                for j,d in enumerate(path):
                    self.assertEqual(set(sum(groups[:j+1],[])),set(range(d,4)))
                for mask in range(16):
                    ready={i for i in range(4) if mask>>i&1}
                    k=runnable(path,ready,"path",len(ready)==4)
                    self.assertTrue(all(x in ready for x in path[:k]))
                    if k<len(path):
                        self.assertNotIn(path[k],ready)

    def test_first_group(self):
        paths=[[0],[2,1,0],[3,0],[1,0]]
        self.assertEqual(order("first",paths)[:4],[(2,3),(2,0),(2,1),(2,2)])
        self.assertEqual(order("back",paths)[:4],[(i,3) for i in range(4)])
        self.assertEqual(order("couple",paths)[:3],[(2,3),(1,2),(1,3)])
        self.assertEqual(order("pair",paths)[:2],[(1,2),(1,3)])

    def test_concurrent_restart(self):
        for err in (0,1,3,9):
            clock=Clock()
            e=Machine(2,[[1],[2]],[14]*2,err,clock)
            e.reset_stats()
            e.bind({0:0,1:1})
            rs=[Stream(i,14,[Node(i+1)]+[Node(t) for t in e.ref[i][:3]],tied=True)
                for i in range(2)]
            seq=order("path",[r.depths() for r in rs])
            self.assertEqual(seq[:4],[(0,j) for j in range(4)])
            resume(e,rs,2,"path",seq,Sim(clock,8),Counter(),clock.read)
            for i,r in enumerate(rs):
                self.assertEqual(r.outputs,e.ref[i])
                if not err:
                    self.assertEqual(len(set(r.sent[:4])),1)

    def test_resume(self):
        for seed in range(15):
            rng=random.Random(seed)
            n=rng.randint(4,12)
            m=rng.randint(1,n)
            if seed%4==0:
                m=n
            clock=Clock()
            inputs=[[rng.randint(1,100)] for _ in range(n)]
            e=Machine(n,inputs,[40]*n,[0,1,3,8][seed%4],clock)
            e.reset_stats()
            e.bind({i:i for i in range(n)})
            rs=[Stream(i,40,[Node(t[0])]) for i,t in enumerate(inputs)]
            for _ in range(11):
                step(e,rs,[min(len(r.path),1+i%4) if seed%2 else len(r.path)
                           for i,r in enumerate(rs)],Counter(),clock.read)
            for policy in POLICIES:
                engine,reqs=deepcopy((e,rs))
                positions=[r.depths() for r in reqs[:m]]
                seq=order(policy,positions)
                for r in reqs:
                    r.limit=len(r.outputs)+12
                    r.sent=[]
                transfer=Sim(engine.clock,len(seq))
                trace=resume(engine,reqs,m,policy,seq,transfer,Counter(),engine.clock.read)
                for t,count,depths,ns,after in trace:
                    for i,(path,k) in enumerate(zip(depths,ns)):
                        if i>=m:
                            self.assertEqual(k,len(path))
                        else:
                            for d in path[:k]:
                                self.assertIn((i,d),seq[:count])
                    self.assertGreaterEqual(after,count)
                for i,r in enumerate(reqs):
                    self.assertEqual(r.outputs,e.ref[i][:r.limit])
                    self.assertEqual(len(r.sent),12)


if __name__=="__main__":
    unittest.main()
