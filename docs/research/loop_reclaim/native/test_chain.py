"""Check the sequence of private KV writes required by the scheduler, CPU only."""
import unittest
from document_chain import serve, Schedule


class Sim:
    n = 4
    width = 4
    tail = 64
    lengths = [1, 3, 1, 5]
    seeds = [0] * 4

    def __init__(self, error=0):
        self.error = error

    def reset_stats(self):
        self.counts = dict(core=0, pre=0, head=0)
        self.packs, self.calls, self.stamps, self.coda = {}, {}, {}, {}

    def run(self, stage, rows):
        self.counts[stage] += len(rows)
        out = []
        for rid, length, token, layer in rows:
            depth = (layer - 2) // 16
            pos = length - self.lengths[rid] - 1
            cell = (rid, pos)
            if stage == "pre":
                self.stamps[cell] = (token, 0)
                self.coda.pop(cell, None)
            elif stage == "core":
                assert self.stamps[cell] == (token, depth)
                if pos > 0:
                    assert self.stamps[(rid, pos-1)][1] > depth
                self.stamps[cell] = token, depth + 1
            else:
                assert layer == 130
                done = self.stamps[cell][1] == 8
                if pos:
                    assert (rid, pos-1) in self.coda
                    assert not done or self.coda[(rid, pos-1)]
                if done:
                    assert token == pos
                self.coda[cell] = done
                miss = not done and self.error and (rid+pos) % self.error == 0
                out.append(pos + 1 + int(miss))
        return out


class Test(unittest.TestCase):
    def test_errors_do_not_corrupt_history(self):
        for p in [Schedule("fast",1,"now"), Schedule("w",3,"wait"),
                  Schedule("balanced",0,"clock",(0, 3, 6))]:
            for period in (0,1,2,3,5,8,11):
                r = serve(Sim(period), p, 24, 0)
                self.assertEqual(r["tokens"], [list(range(1,25))]*4)
                if p.phases:
                    self.assertLessEqual(max(r["groups"]),3)
                    self.assertTrue(all(t%8 in p.phases for t in r["failed_at"]))

    def test_same_spacing_fixed_drift(self):
        r = serve(Sim(5), Schedule("w",3,"wait"), 24, 0)
        self.assertGreater(max(r["groups"]),3)

    def test_relock(self):
        for period in (0,1,3,7):
            r = serve(Sim(period), Schedule("locked",3,"wait",relock=True), 24, 0)
            self.assertEqual(r["tokens"], [list(range(1,25))]*4)
            self.assertLessEqual(max(r["groups"]),3)
            if period == 1:
                self.assertIn(0, r["groups"])

    def test_wait16_is_a_clock(self):
        a = serve(Sim(4), Schedule("two",0,"clock",(0,4)), 24, 0)
        b = serve(Sim(4), Schedule("wait",4,"wait"), 24, 0)
        for k in ("groups","tokens","failed_at","wasted","proposed"):
            self.assertEqual(a[k],b[k])


if __name__ == "__main__":
    unittest.main()
