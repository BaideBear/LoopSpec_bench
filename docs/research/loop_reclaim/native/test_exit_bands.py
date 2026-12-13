"""Verify the two-position rescue condition using real speculative transitions."""
from collections import Counter
from itertools import combinations,product
import unittest

from audit_chain_runtime import update
from document_cadence import advance
from frontier import Node,Stream


def next_state(path,correct):
    tokens=list(range(11,11+len(path)))
    pred=[x+1 if ok else 100+x for x,ok in zip(tokens,correct,strict=True)]
    before=Stream(0,len(path)+1,[Node(t,2*d) for d,t in zip(path,tokens)],outputs=[11],tied=True)
    advance(before,pred,1.,2,"eight_copy",Counter())
    after,ids,committed,_,_=update(tokens,list(path),list(range(len(path))),pred,0,len(path))
    assert (before.depths(),[n.token for n in before.path],before.outputs[1:])==(after,ids,committed)
    return after


class Test(unittest.TestCase):
    def test_one(self):
        for d in (1,2,3):
            for guess in (True,False):
                p=next_state([d],[guess])
                self.assertEqual(p,[d+1] if d<3 else [])

    def test_guard(self):
        # A missing band numbered 1 is never required by the next graph.
        for root,second in product((True,False),repeat=2):
            p=next_state([3,2],[root,second])
            self.assertEqual(p,[3] if root else [0])
            self.assertNotIn(1,p)
            if not root:
                self.assertEqual(next_state(p,[True]),[1])

    def test_all_short_paths(self):
        # A first read of reclaimed KV in the very next graph is unsafe.
        safe=set()
        for n in (1,2,3):
            for depths in combinations((1,2,3),n):
                p=depths[::-1]
                for block in range(min(p)):
                    if all(block not in next_state(p,y) for y in product((False,True),repeat=n)):
                        safe.add((p,block))
        self.assertEqual(safe,{((d,),i) for d in (1,2,3) for i in range(d)}|{((3,2),1)})

    def test_unguarded(self):
        # Reset to R0 defeats both the two-position shallow release
        # and immediate release of the only unused band of a three-item chain.
        for p in ([3,1],[2,1],[3,2,1]):
            self.assertIn(0,next_state(p,[False]*len(p)))


if __name__=="__main__":
    unittest.main()
