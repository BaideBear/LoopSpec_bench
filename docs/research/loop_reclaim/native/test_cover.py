"""CPU tests of upload set ordering, scarce slots and adversarial corrections."""
import unittest
from itertools import combinations
import cover_policy
import test_lease
from cover_study import bind


class Check(unittest.TestCase):
    def test_all_masks(self):
        for n in range(5):
            for p in combinations(range(4),n):
                path=p[::-1]
                for mask in range(16):
                    owner={(3,b) for b in range(4) if mask>>b&1}
                    items=cover_policy.order(3,path,owner,8)
                    self.assertEqual(sorted(x[-1] for x in items),
                                     [(3,b) for b in range(4) if not mask>>b&1])
                    for i,count,pos,b,key in items:
                        self.assertEqual(i,next((k for k,d in enumerate(path) if d<=b),n))
                        self.assertEqual(count,sum(x[0]==i for x in items))

    def test_shortage(self):
        a=cover_policy.order(1,[1,0],{},0)
        b=cover_policy.order(2,[3,2,1,0],{},1)
        self.assertEqual([x[-1] for x in sorted(a+b)[:4]],[(2,3),(1,1),(1,2),(1,3)])

    def test_slow(self):
        old=test_lease.ARMS
        try:
            test_lease.ARMS=cover_policy.ARMS
            with bind():
                test_lease.Checks("test_slow").test_slow()
        finally:
            test_lease.ARMS=old


if __name__=="__main__":
    unittest.main()
