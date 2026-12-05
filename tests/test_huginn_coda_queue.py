import importlib.util
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch


PATH = Path(__file__).resolve().parents[1] / (
    "docs/research/global_speculation_forest/experiments/"
    "20261205-huginn-coda-only-fixed64/driver.py")
SPEC = importlib.util.spec_from_file_location("coda_queue_driver", PATH)
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


class CodaQueueTests(TestCase):
    def test_coda_cannot_race_formal_or_native_gpu_work(self):
        with patch.object(DRIVER, "live", return_value=False):
            self.assertEqual(DRIVER.prerequisite_reason(
                dict(stage="actual_inference"), dict(stage="waiting")), "formal_panel_live")
            self.assertEqual(DRIVER.prerequisite_reason(
                dict(stage="complete", completed_groups=64), dict(stage="waiting")),
                "native_qualification_live_or_waiting")
            for terminal in ("complete", "complete_with_failures", "failed"):
                self.assertIsNone(DRIVER.prerequisite_reason(
                    dict(stage="complete", completed_groups=64), dict(stage=terminal)))
            with self.assertRaises(ValueError):
                DRIVER.prerequisite_reason(
                    dict(stage="complete_with_failures", completed_groups=63), dict(stage="complete"))
        with patch.object(DRIVER, "live", side_effect=(False, True)):
            self.assertEqual(DRIVER.prerequisite_reason(
                dict(stage="complete", completed_groups=64, pid=1),
                dict(stage="complete", pid=2)), "native_controller_exiting")
