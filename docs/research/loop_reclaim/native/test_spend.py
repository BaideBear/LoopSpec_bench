"""Run only on n33. Check causal selection, aging and adversarial transfers."""
import unittest

from spend_study import policy,bind
from spend_admit import latest_two
import test_lease


class Check(unittest.TestCase):
    def test_deadlines(self):
        self.assertEqual(latest_two([3,0],100,40),500)
        self.assertEqual(latest_two([3,2],100,40),520)
        self.assertEqual(latest_two([0],100,40),400)

    def test_aging(self):
        active=list(range(9))
        paths={j:[3,2] for j in range(12)}
        left=[24]*12
        at=[0]*10+[1230,1250]
        cfg=dict(tick_ms=40.,copy_ms=200/3)
        for mode in policy.ARMS:
            self.assertEqual(policy.admissions(mode,1250,active[:8],paths,left,[9,10,11],at,cfg)[0],9)

    def test_price(self):
        for mode in ("strict","spend","lru20"):
            c=policy.Cache(mode)
            active=list(range(10))
            ds={j:[1] for j in active}
            c.owner.update({(8,b):32+b for b in range(4)})
            c.last.update({(8,b):0 for b in range(4)})
            c.loaded.update({(8,b):-1 for b in range(4)})
            c.used.update(c.owner)
            k=c.allocate(active,ds,c.ready(active,0),[9]*10)
            ops=c.plan(active,ds,[9]*10,k,0)
            if mode=="strict":
                self.assertEqual(ops,[])
            else:
                self.assertEqual(len(c.charged),1)
                self.assertEqual(len(ops),1)
                self.assertEqual(ops[0][:2],[9,1])

    def test_slow(self):
        old=test_lease.ARMS
        try:
            test_lease.ARMS=policy.ARMS
            with bind():
                test_lease.Checks("test_slow").test_slow()
        finally:
            test_lease.ARMS=old


if __name__=="__main__":
    unittest.main()
