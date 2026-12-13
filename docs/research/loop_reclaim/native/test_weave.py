"""Exhaust the four-depth pause states and verify fixed-volume comparisons."""
from itertools import combinations
from collections import Counter
import unittest
from weave_policy import MODES,cfg_for,choose,masks,PLAN


class Test(unittest.TestCase):
    def test_masks(self):
        paths=[list(reversed(p)) for n in range(1,5) for p in combinations(range(4),n)]
        for i in range(len(paths)):
            block=[paths[(i+k)%len(paths)] for k in range(8)]
            results={a:choose(a,block,i) for a in MODES}
            for name,rows in results.items():
                wanted={"kv":0,"all":32}.get(name,16)
                self.assertEqual(sum(map(len,rows)),wanted)
                for k,row in enumerate(rows):
                    self.assertEqual(sorted(set(row)),row)
                    self.assertTrue(set(row)<=set(range(4)))
                    if name not in ("all","kv","stripe"):
                        self.assertEqual(len(row),2)
                    if name in ("early","retry"):
                        self.assertIn(block[k][0],row)
            self.assertEqual(sorted(results["shuffle"]),sorted(results["retry"]))
            for a,b in zip(results["early"],results["late"]):
                self.assertEqual(sorted(a+b),list(range(4)))

    def test_schedule(self):
        for n in PLAN:
            c=cfg_for(n,20)
            self.assertEqual(Counter(c["warm"]),{i:c["n"]//4 for i in range(4)})
            self.assertEqual(len(set(c["arms"])),len(c["arms"]))
            for m in MODES:
                self.assertEqual(masks(m,[[0]]*c["n"],c["seed"])[:8],[[]]*8)


if __name__=="__main__":
    unittest.main()
