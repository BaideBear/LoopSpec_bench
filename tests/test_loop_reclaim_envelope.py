"""Check fair tie allocation and partial-identification assumptions on cluster CPU."""

import itertools
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from prefix_envelope import even_oracle, envelope


class EnvelopeTests(unittest.TestCase):
    def test_fair_residuals(self):
        # Independent enumeration of feasible max-min fair allocations.
        cap = [0, 1, 3, 4, 5]
        candidates = list(itertools.product(*(range(c + 1) for c in cap)))
        for budget in range(sum(cap) + 2):
            feasible = [x for x in candidates if sum(x) <= budget]
            best = max(tuple(sorted(x)) for x in feasible)
            fair = [x for x in feasible if tuple(sorted(x)) == best]
            for demand in candidates:
                value = max(sum(map(min, x, demand)) for x in fair)
                self.assertEqual(value, even_oracle(cap, demand, budget))

    def test_alignment(self):
        for filename in ["budget01.json", "budget02.json", "budget03.json"]:
            data = json.loads((ROOT / "evidence" / filename).read_text())
            for name in data["results"]:
                if not name.startswith("draft-"):
                    continue
                report = envelope(data, name)["all"]
                self.assertTrue(0 < report["common"] <= report["live"])
                self.assertLessEqual(report["common_draft"], report["common_native"])
                self.assertLessEqual(report["actual"], report["native"][0])
                for kind in ("fixed", "fair", "native"):
                    a, b = report[kind]
                    self.assertTrue(0 < a <= b <= report["native"][1])


if __name__ == "__main__":
    unittest.main()
