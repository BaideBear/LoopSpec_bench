from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, read_json
from scripts.audit_forest_probe import audit


SOURCE = ROOT / "docs/research/global_speculation_forest/experiments/20261203-execution-budget/b64.json.gz"


class ForestProbeAuditTests(TestCase):
    def test_accepts_archived_same_card_evidence(self):
        rows = audit(SOURCE)
        self.assertEqual(len(rows), 7)
        self.assertEqual({r["gpu_uuid"] for r in rows}, {"GPU-deacbfb9-4b41-7164-082e-5cf5961071d8"})

    def test_rejects_false_output_work_speed_and_source_claims(self):
        original = read_json(SOURCE)
        mutations = [
            lambda r: r["arms"]["global2"]["timing"]["requests"][0].update(output_sha256="0" * 64),
            lambda r: r["arms"]["global2"]["timing"]["forest"].update(selected_cells=1),
            lambda r: r["arms"]["global2"].update(speedup=10),
            lambda r: r["sources"].update({"bench/recurrent/forest.py": "0" * 64}),
            lambda r: r["arms"]["global2"]["timing"].update(gamma=99),
        ]
        for index, mutate in enumerate(mutations):
            value = deepcopy(original)
            mutate(value)
            with self.subTest(index=index), patch("scripts.audit_forest_probe.read_json", return_value=value):
                with self.assertRaises(ValueError):
                    audit(SOURCE)
