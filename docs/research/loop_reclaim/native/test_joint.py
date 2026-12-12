"""Check the temporal ordering of multi-role coda decisions on the cluster."""
import unittest
from test_chain import Sim
from document_joint import Arm, joint_serve
from document_chain import Schedule, serve


class Checks(unittest.TestCase):
    def test_chains(self):
        for interval in [0,1,2,5,7,11]:
            e = Sim(interval)
            e.joint = True
            baseline = serve(e,Schedule("w",2,"wait"),24,0)
            for checks in [(),(4,),(6,),(4,6)]:
                a = joint_serve(e,Arm("joint",checks=checks),24,0)
                b = joint_serve(e,Arm("serial",checks=checks,joint=False),24,0)
                for k in ["tokens","proposed","hits","ticks","corrected","waste"]:
                    self.assertEqual(a[k],b[k])
                self.assertEqual(a["tokens"],baseline["tokens"])
                if not checks:
                    self.assertEqual(a["waste"],baseline["wasted"])
                    self.assertEqual(a["ticks"],baseline["ticks"])

    def test_repair(self):
        class Repair(Sim):
            def run(self,stage,rows):
                result = super().run(stage,rows)
                if stage == "head":
                    for i,(rid,l,token,_) in enumerate(rows):
                        if self.stamps[rid,l-self.lengths[rid]-1][1] == 2:
                            result[i] += 1
                return result

        e = Repair()
        e.joint = True
        a = joint_serve(e,Arm("repair",checks=(4,)),24,0)
        self.assertGreater(a["corrected"],0)
        self.assertEqual(a["root_misses"],0)
        self.assertEqual(a["tokens"],[list(range(1,25))]*4)


if __name__ == "__main__":
    unittest.main()
