"""n33 CPU checks, both clocks and slow edges on every real scheduler."""
import unittest
import test_lease
import stretch_study as study


class Checks(unittest.TestCase):
    def test_loads(self):
        for n in (92,93):
            a=study.order(n)
            self.assertEqual(len(a),10)
            self.assertEqual(set(a),{f"{ms}/{j}" for ms in study.HORIZONS for j in study.ARMS})
            x,y=[study.arrivals(study.base.BATCH[n][0],48,8,h) for h in study.HORIZONS]
            self.assertEqual(sorted(x),x)
            self.assertEqual(sorted(y),y)
            self.assertTrue(all(a<=b for a,b in zip(x,y,strict=True)))

    def test_slow(self):
        old=test_lease.ARMS
        try:
            test_lease.ARMS=study.ARMS
            with study.bind():
                test_lease.Checks("test_slow").test_slow()
        finally:
            test_lease.ARMS=old


if __name__=="__main__":
    unittest.main()
