"""CPU-only scheduler checks. Run with CUDA hidden on n33."""
from collections import Counter
import random
import unittest
from frontier import Stream,Node
from pool_policy import LANES,ends,frame,predict
from lease_policy import ARMS,dormant
from lease_runtime import serve
from itertools import combinations
from audit_chain_runtime import update


class Fake:
    n=8
    width=4
    def __init__(self,slow):
        self.slow=slow

    def reset(self):
        self.calls=Counter()
        self.counts=Counter()
        self.packs=Counter()
        self.events=[]
        self.last=self.now=0.
        self.private={i:i for i in range(8)}
        self.slots={4*i+b:(i,b,0.) for i in range(8) for b in range(4)}
        self.rejects=0

    def reset_stats(self):
        pass

    def run(self,name,rows):
        self.calls[name]+=1
        self.counts[name]+=len(rows)
        if name!="head":
            return
        self.now+=.038
        out=[]
        for i,p,t,d in rows:
            if self.level[i,p]<3 and (p+self.calls[name]+i)%17==0:
                out.append(t+5)
                self.rejects+=1
            else:
                out.append(t+1)
        self.predictions=out
        return out

    def enter(self,j,r):
        self.last=max(self.last,self.now)+.003
        self.private[r.idx]=j

    def push(self,j,d,slot):
        self.last=max(self.last,self.now)+self.slow
        self.slots[slot]=(j,d,self.last)
        self.events.append(self.last)

    def ready(self):
        return sum(t<=self.now for t in self.events)

    def publish(self,rows,cache):
        self.level={}
        assert 0<sum(k for _,_,_,k in rows)<=32
        for j,i,p,k in rows:
            assert self.private[i]==j
            for h,d in enumerate(p[:k]):
                u,b,t=self.slots[cache.owner[j,d]]
                assert (j,d)==(u,b) and t<=self.now
                self.level[i,len(self.rs[j].outputs)+1+h]=d

    def wait(self):
        self.now=self.events[self.ready()]

    def finish(self):
        self.now=max(self.last,self.now)

    def results(self):
        return []


class Checks(unittest.TestCase):
    def test_geometry(self):
        occupied=[]
        for s in range(36):
            occupied.extend(range(frame(s),frame(s)+32))
        for i in range(LANES):
            for start in ends(i):
                occupied.extend([start,start+1])
        self.assertEqual(sorted(occupied),list(range(1192)))

    def test_forecast(self):
        self.assertEqual(predict([3,2,1,0],3,7),[3,2,0])
        self.assertEqual(predict([3,2],2,2),[3])
        self.assertEqual(predict([1,0],2,5),[2,1,0])
        self.assertEqual(predict([3],1,1),[])

    def test_no_reread_until_a_correction(self):
        cases=0
        for w in range(1,5):
            for ds in combinations(range(4),w):
                p=list(reversed(ds))
                for left in range(w,7):
                    for b in range(4):
                        if not dormant(p,left,b):
                            continue
                        for k in range(1,w+1):
                            self.assertNotIn(b,p[:k])
                            # Every possible first mismatch and clean pass.
                            for cut in range(k+1):
                                ys=list(range(1,k+1))
                                if cut<k:
                                    ys[cut]=-1
                                q,_,ok,_,bad=update(list(range(w)),p,list(range(k)),ys,0,left)
                                if not bad and q:
                                    self.assertTrue(dormant(q,left-len(ok),b))
                                cases+=1
        self.assertGreater(cases,30)

    def test_slow(self):
        for mode in ARMS:
            for delay in (.002,.012,.025,.046):
                g=random.Random(73)
                e=Fake(delay)
                rs=[]
                for j in range(48):
                    path=sorted(g.sample(range(4),g.randint(1,4)),reverse=True)
                    rs.append(Stream(j,1+g.randrange(9,29),
                             [Node(1000*j+k,2*d) for k,d in enumerate(path)],[1000*j],[],True))
                e.rs=rs
                row=serve(e,e,rs,dict(tick_ms=40.,copy_ms=200/3),mode,[0.]*48)
                self.assertGreater(e.rejects,0)
                for j,r in enumerate(rs):
                    self.assertEqual(r.outputs,list(range(1000*j,1000*j+r.limit)))
                self.assertEqual(row["reloads"],len(e.events)-160)


if __name__=="__main__":
    unittest.main()
