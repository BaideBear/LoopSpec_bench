"""CPU-only artificial arrivals and R32 corrections, for n33."""
from collections import Counter
import unittest
from frontier import Stream,Node
from mapped_runtime import ARMS,serve


class Fake:
    n=8
    width=4
    def __init__(self,wrong,slow):
        self.wrong=wrong
        self.slow=slow
        self.calls=Counter()
        self.counts=Counter()
        self.in_buffer=None
        self.log=[]
        self.time=0.
        self.fix=False
    def run(self,key,rows):
        self.calls[key]+=1
        self.counts[key]+=len(rows)
        if key=="head":
            self.time+=.04
            return [999 if self.wrong and self.calls[key]==1 and i==0 and p==2 else t+1
                    for i,p,t,d in rows]
        for i,p,t,d in rows:
            assert not ((self.in_buffer or self.fix) and i==self.donor and 34<=d<66)
    def masks(self):
        return [15]*8
    def reset_stats(self):
        pass
    def reset(self):
        pass
    def fence(self):
        self.fix=False
    def abort(self,i,a,b):
        assert self.in_buffer==b
        self.in_buffer=None
        self.log.append("repair")
        self.fix=True
    def results(self):
        return self.log
    def stage(self,i,a,b,r):
        assert self.in_buffer is None and r.idx==8
        self.donor=i
        self.in_buffer=b
        self.log.append("load")
    def follow(self,i,a,j):
        assert self.in_buffer==j
        self.log.append("follow")
    def offer(self,i,a,j,bands):
        assert bands==[2,1,0]
    def available(self):
        return not self.slow
    def admit(self,i,a,j,r,layers):
        assert self.in_buffer==j
        self.in_buffer=None
        self.log.append("admit")
    def switch(self,i,a,j,old,new,layers):
        assert not old.path
    def extra(self):
        return {}
    def finish(self):
        assert not self.in_buffer and not self.fix


class Test(unittest.TestCase):
    def test_aliases(self):
        from itertools import product
        from mapped_layout import initial,successor,validate,pages
        for seq in product((0,1,2,7),repeat=5):
            lanes=list(range(9))
            layout=[initial(i) for i in range(8)]
            for i in seq:
                p=layout[i]
                q=successor(p)
                assert q[3]==p[1] and q[2]==p[2] and q[1]==p[0] and q[0]==p[3]
                assert successor(successor(q))==p
                prior=pages(i,p,lanes[i])
                after=pages(i,q,lanes[8])
                assert not set(prior[66:])&set(after[98:])
                assert not set(prior[98:])&set(after[34:])
                lanes[i],lanes[8]=lanes[8],lanes[i]
                layout[i]=q
                validate(layout,lanes)
        broken=[initial(i) for i in range(8)]
        with self.assertRaises(AssertionError):
            validate(broken,[0]*9)
        broken[0][3]=broken[0][1]
        with self.assertRaises(AssertionError):
            validate(broken,list(range(9)))

    def test_interleave(self):
        for mode in ARMS:
            for bad in (True,False):
                for slow in (True,False):
                    e=Fake(bad,slow)
                    paths=[[3,2]]+[[3,2,1,0]]*9
                    streams=[Stream(i,3 if i==0 else 7,[Node(11+k,2*d) for k,d in enumerate(p)],
                                    outputs=[11],tied=True) for i,p in enumerate(paths)]
                    c=dict(initial=8,cap=8,backed=True,tick_ms=40.,copy_ms=200/3)
                    r=serve(e,e,streams,c,mode,[0]*9+[55],clock=lambda:e.time)
                    self.assertEqual(r["tokens"][0],[11,999,1000] if bad else [11,12,13])
                    self.assertEqual(r["tokens"][8],list(range(11,18)))
                    self.assertEqual("repair" in e.log,bad and mode in ("copy","rename","preload","relay"))
                    advanced=any(8==i for t,ops,_,_,_,rows,_ in r["events"] if t<79 for i,p,k in rows)
                    self.assertEqual(advanced,not slow and not bad and mode in ("copy","rename","relay"))


if __name__=="__main__":
    unittest.main()
