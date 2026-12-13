"""n33 CPU checks, both clocks and slow edges on every real scheduler."""
import unittest
import test_lease
import cap_study as study
from pathlib import Path
import json
from audit_pool import run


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

    def test_identical_old_actions(self):
        # Require the same addresses, graph rows, replacements and users
        # for every old strict and phase9 event, including the light load.
        count=0
        for n in (92,93):
            for tag in ("traffic","stretch"):
                f=Path(f"{tag}{n}.json")
                d=json.loads(f.read_text())
                self.assertEqual(d["status"],"ok")
                for r in d["runs"]:
                    if r["arm"] not in ("phase9","strict"):
                        continue
                    v=d
                    if tag=="stretch":
                        v=dict(d,arrivals=r["arrivals"],cfg=dict(d["cfg"],horizon_ms=r["horizon_ms"]))
                    arm="cap3" if r["arm"]=="strict" else r["arm"]
                    run(v,dict(r,arm=arm),study)
                    count+=1
        self.assertEqual(count,24)
        print("Reconstructed prior timing runs",count)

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
