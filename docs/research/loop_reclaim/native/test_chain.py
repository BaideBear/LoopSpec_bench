"""Exercise deferred coda, depth ties, interruptions and incorrect guesses on n33 CPU."""
from collections import Counter
from itertools import combinations
import unittest
from frontier import Stream,Node
from chain_runtime import select_rows,fused_step


class Fake:
    n=8
    def __init__(self,bad):
        self.bad=bad
        self.heads=[]
    def run(self,kind,rows):
        if kind=="head":
            self.heads.append([k for i,k,_,_ in rows if i==self.n])
            return [1000 if i==8 and k==2+self.bad else k+10 for i,k,t,d in rows]


def walk(p,mode,bad=-2):
    e=Fake(bad)
    r=Stream(8,15,[Node(11+i,2*d) for i,d in enumerate(p)],outputs=[11],tied=True)
    top=1 if mode=="one" else min(3,len(p))
    visits=[]
    stats=Counter()
    for tick in range(12):
        path=r.depths()
        d,ids=select_rows(path,mode,len(r.sent),top)
        e.window=d
        visits.append((d,ids))
        # A fresh ordinary root is present in every fake graph.
        a=Stream(0,3,[Node(11)],outputs=[11],tied=True)
        past=len(r.sent)
        _,_,stop=fused_step(e,[(0,a),(8,r)],[[0,[0],1],[8,path,len(ids)]],ids,stats,lambda:1.)
        assert e.heads[-1]==([2+past+i for i in ids] if d==3 else [])
        assert r.depths()==sorted(r.depths(),reverse=True)
        if stop or len(r.sent)==top:
            return visits,r,stats
    raise AssertionError("did not finish")


class Test(unittest.TestCase):
    def test_complete(self):
        for width in range(1,5):
            for q in combinations(range(4),width):
                p=q[::-1]
                for mode in ("one","serial","first","sweep"):
                    visits,r,_=walk(p,mode)
                    used=p[:1 if mode=="one" else 3]
                    self.assertEqual(r.outputs,list(range(11,12+len(used))))
                    self.assertEqual(sum(len(ids) for _,ids in visits),sum(4-x for x in used))
                    if mode=="sweep":
                        self.assertEqual([d for d,ids in visits],list(range(min(used),4)))

    def test_rejection(self):
        for bad in (0,1,2):
            for method in ("serial","first","sweep"):
                _,r,stats=walk([3,2,1,0],method,bad)
                self.assertEqual(r.outputs,[*range(11,12+bad),1000])
                self.assertEqual(r.depths(),[0])
                self.assertEqual(stats["miss"],1)

    def test_interrupted_ties(self):
        # A full slot accepts a chain after the shallower position caught up.
        r=Stream(2,6,[Node(11,6),Node(12,6),Node(13,6),Node(14,0)],outputs=[11],tied=True)
        e=Fake(-2)
        fused_step(e,[(2,r)],[[2,[3,3,3,0],3]],[],Counter(),lambda:2.)
        self.assertEqual(r.outputs,[11,12,13,14])
        self.assertEqual(r.depths(),[0])
        self.assertEqual(r.sent,[2.]*3)


if __name__=="__main__":
    unittest.main()
