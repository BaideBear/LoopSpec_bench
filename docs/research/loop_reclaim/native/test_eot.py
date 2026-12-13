"""n33 CPU tests with causal R32 answers, deliberately wrong EOS and delayed restores."""
import unittest
from collections import Counter
from frontier import Stream,Node
from test_lease import Fake
from eot_policy import Cache,ARMS,STOP,advance
from eot_runtime import serve


class Alternating(Fake):
    def run(self,name,rows):
        result=super().run(name,rows)
        if name!="head":
            return result
        self.predictions=[]
        for i,p,t,d in rows:
            j=self.private[i]
            depth=self.level[i,p]
            assert t not in STOP
            target=3+j%11
            end=p==target
            if self.wrong and depth!=3 and (p+depth+j)%5==0:
                end=not end
            self.predictions.append(STOP[(j+p)%2] if end else t+1)
        return self.predictions


class Checks(unittest.TestCase):
    def test_streams(self):
        for name in ARMS:
            for wrong in (False,True):
                for dt in (.002,.014,.048):
                    e=Alternating(dt)
                    e.wrong=wrong
                    rs=[Stream(j,16,[Node(100*j)]) for j in range(48)]
                    for r in rs:
                        r.stop=False
                    e.rs=rs
                    row=serve(e,e,rs,dict(tick_ms=40.),name,[0]*48)
                    for j,y in enumerate(row["tokens"]):
                        n=3+j%11
                        self.assertEqual(y,list(range(100*j+1,100*j+n))+[STOP[(j+n)%2]])
                    if name in ("blind9","nine","hard","suppress"):
                        self.assertEqual(len(row["drops"]),0)
                    if name=="seal" and not wrong:
                        self.assertEqual(row["reloads"],0)

    def test_eligibility(self):
        for mode in ("hard","suppress","last","seal"):
            c=Cache(mode)
            c.owner.update({(8,b):32+b for b in range(4)})
            c.last.update({(8,b):0 for b in range(4)})
            c.loaded.update({(8,b):-1 for b in range(4)})
            c.used.update(c.owner)
            active=list(range(10))
            paths={j:[3,2] for j in active}
            left={j:9 for j in active}
            k=c.allocate(active,paths,c.ready(active,0))
            c.plan(active,paths,left,k,0,[0])
            self.assertEqual(len(c.drops),2 if mode=="seal" else 0)
            if c.drops:
                self.assertEqual({x[2] for x in c.drops},{0,1})
                self.assertEqual(c.claimed,{0})


if __name__=="__main__":
    unittest.main()
