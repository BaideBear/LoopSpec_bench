"""Cluster CPU checks with poisoned slots, pauses, and changing periods."""
from collections import Counter
from itertools import combinations_with_replacement
import random
import unittest

from document_cadence import Node, Request, POLICIES, advance, prompt_steps, serve
from document_stream import serve as old_serve
from test_stream import Machine, Clock
from document_recycle import copied, Guess, fill


class Tests(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(copied([9,8,7,1,8,5,9,8],2),[7,1])
        self.assertEqual(copied([4,1,4,6,4],3),[6,4])
        self.assertEqual(copied([1,3,9],2),[])
        r=Request(0,[9],9,0.)
        r.outputs=[2]
        r.path=[Node(2,4),Node(3,2),Guess(4,2,origin="copy")]
        stats=Counter()
        advance(r,[6,5,7],1.,1,"four_recycle",stats)
        self.assertEqual(r.discarded,[5,7])
        self.assertEqual(r.path,[Node(2,5),Node(6)])
        self.assertEqual(stats["copy_lost"],1)
        self.assertEqual(stats["waste"],6)
        advance(r,[6,8],2.,1,"four_recycle",stats)
        self.assertEqual(r.discarded,[])

    def test_sources(self):
        for mode in ("eight_fallback","eight_priority","eight_tail","switch_tail"):
            for cap in (3,4,16):
                reqs=[]
                for i in range(2):
                    r=Request(i,[2+i,9],9,0.)
                    r.done=2
                    r.outputs=[3]
                    r.sent=[float(i)]
                    r.path=[Node(3)]
                    r.discarded=[8]
                    reqs.append(r)
                counts={0:1,1:1}
                fill(reqs,[[],[]],counts,cap,mode,Counter())
                sources=[x.origin for r in reqs for x in r.path[1:]]
                if cap==3:
                    self.assertEqual(sources,["recycle" if mode=="eight_fallback" else "copy"])
                if cap==4 and mode.endswith("_tail"):
                    self.assertEqual(sources,["copy","copy"])
                if cap==16:
                    self.assertEqual(sources,["recycle","copy","copy"])

    def test_join(self):
        for mismatch in (True,False):
            r=Request(0,[9],7,0.)
            r.outputs=[1]
            r.path=[Node(1,7),Node(2,6),Node(3,4)]
            stats=Counter()
            advance(r,[7 if mismatch else 2,3,4],5.,2,"switch",stats)
            if mismatch:
                self.assertEqual(r.outputs,[1,7])
                self.assertEqual(r.path,[Node(7)])
                self.assertEqual(stats["waste"],14)
                self.assertEqual(stats["discarded_mature"],1)
            else:
                self.assertEqual(r.outputs,[1,2,3])
                self.assertEqual(r.sent,[5.,5.])
                self.assertEqual(r.path,[Node(3,6),Node(4)])
                self.assertEqual(stats["accepted"],2)

    def test_causal_bound(self):
        for size in range(1,7):
            r=Request(0,[9]*size,7,0.)
            for seq in combinations_with_replacement(range(9),size):
                r.ages=list(reversed(seq))
                r.done=seq.count(8)
                for n in range(size-r.done+1):
                    for q in (1,2):
                        updated=r.ages[:]
                        steps=dict(prompt_steps(r,n,q))
                        self.assertEqual(len(steps),n)
                        for i,value in steps.items():
                            self.assertTrue(1<=value-updated[i]<=q)
                            if value<updated[i]+q and value!=8:
                                self.assertTrue(i and updated[i-1]==value)
                            updated[i]=value
                        self.assertEqual(updated,sorted(updated,reverse=True))

    def test_reuse(self):
        total=Counter()
        for seed in range(14):
            rng=random.Random(seed)
            n=rng.choice([4,8,12])
            prompts=[[rng.randrange(100) for _ in range(rng.randint(1,27))] for _ in range(3*n)]
            limits=[rng.randint(2,28) for _ in prompts]
            times=[i*(seed%5) for i in range(len(prompts))]
            clock=Clock()
            m=Machine(n,prompts,limits,[0,1,7,11][seed%4],clock)
            m.batch.docs=[[] for p in prompts]
            m.batch.owners=list(range(len(prompts)))
            kwargs=dict(clock=clock.read,wait=clock.sleep)
            for method in POLICIES:
                row=serve(m,times,limits,method,**kwargs)
                self.assertEqual(row["tokens"],m.ref)
                self.assertEqual(sum(t[8] for t in row["ticks"]),sum(limits))
                if method=="eight" and seed%5==0:
                    other=old_serve(m,times,limits,"shortest",**kwargs)
                    for key in ("calls","rows","times","tokens"):
                        self.assertEqual(row[key],other[key])
                if method in ("switch","slack","four_copy","four_recycle"):
                    total.update(row["stats"])
        for key in ("changes","parked","simultaneous","discarded_mature","causal_stops","copy_tries","recycle_tries"):
            self.assertGreater(total[key],0,key)


if __name__=="__main__":
    unittest.main()
