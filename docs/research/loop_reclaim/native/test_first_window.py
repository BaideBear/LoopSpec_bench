"""Tiny queues with hand-computed necessary byte counts (n33 CPU)."""
import unittest
from first_window import bound


def queue(depths):
    return dict(cfg=dict(initial=8,length=100),inputs=list(range(24)),
                arrivals=[0]*24,initial=[[0]]*8+[[d] for d in depths])


class Windows(unittest.TestCase):
    def test_no_savings(self):
        v=bound(queue([0]*16))
        self.assertEqual(v["eligible"],[])
        self.assertEqual(v["whole"]["GB"],round(16*132*21120*100/1e9,6))
        self.assertEqual(v["whole"]["GB"],v["all_roots"]["GB"])

    def test_last_concession(self):
        v=bound(queue([3,3,2]+[0]*13))
        for i,layers in enumerate([16*132-96,16*132-2*96,16*132-2*96-64]):
            self.assertEqual(v["best_by_count"][i]["GB"],round(layers*21120*100/1e9,6))
        self.assertEqual(v["r24"]["GB"],v["all_roots"]["GB"])

    def test_late_burst(self):
        d=queue([3,3]+[0]*14)
        d["arrivals"][-14:]=[1500]*14
        v=bound(d)
        self.assertEqual(v["whole"]["window_ms"],[1500,2000])
        self.assertEqual(v["whole"]["GB"],round(14*132*21120*100/1e9,6))
        self.assertEqual(v["all_roots"]["GB"],v["whole"]["GB"])


if __name__=="__main__":
    unittest.main()
