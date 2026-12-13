"""Host decisions with independent fake device clocks. Run on n33."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import gate_window as g
import test_split_window as sim


class Test(unittest.TestCase):
    def setUp(self):
        sim.clock=sim.Clock()
        patcher=patch.object(g.torch,"cuda",sim.clock)
        patcher.start()
        self.addCleanup(patcher.stop)
        p=self.p=g.GatePool.__new__(g.GatePool)
        p.e=SimpleNamespace(n=8,window=3,calls={"head":5},
                            att=SimpleNamespace(storage=[sim.Memory()]))
        p.active=p.in_buffer=7
        p.load=sim.Stream()
        p.history=lambda j:([sim.Memory()],7)
        p.checks,p.waves,p.avoided,p.consumed=[],[],[],[]
        p.partial_copy=None
        p.last_masks=[15]*7+[7]
        self.path=[3,2,1]
        p.active_ref=SimpleNamespace(idx=8,depths=lambda:self.path,sent=[])

    def test_issue(self):
        p=self.p
        p.mode="predict_first"
        p.after(0)
        p.after(1)
        self.assertEqual(p.e.window,2)
        self.assertTrue(p.available())  # stale prediction must be replaceable
        self.assertEqual(p.checks,[])
        self.path=[2,1]
        for part in p.waves[0][4]:
            ready=part[-1]
            ready.query=lambda ev=ready:ev.time<=sim.clock.main.time
        for p.mode,h in g.CHECK.items():
            for t in [0,5,10]:
                sim.clock.main.time=t
                ok=p.available()
                self.assertEqual(ok,t>=5*(1+h))
                self.assertEqual(p.checks[-1][:4],(0,5,h,ok))
        sim.clock.main.time=5
        p.before(0)
        self.assertEqual(sim.clock.main.time,5)
        p.before(1)
        self.assertEqual(sim.clock.main.time,10)

    def test_blocked(self):
        p=self.p
        p.mode="predict_idle_both"
        p.after(0)
        p.after(1)
        self.assertEqual(p.avoided,[[7,5,2,p.last_masks]])
        self.assertEqual((p.e.window,p.waves,p.partial_copy),(3,[],None))
        p.last_masks=[15]*8
        p.after(0)
        p.after(1)
        self.assertEqual(p.e.window,2)
        self.assertEqual(len(p.waves),1)

    def test_deterministic(self):
        p=self.p
        p.mode="predict_idle_first"
        self.path=[1,0]
        p.e.window=1
        p.after(0)
        p.after(1)
        self.assertEqual(p.e.window,2)
        self.assertEqual(p.avoided,[])


if __name__=="__main__":
    unittest.main()
