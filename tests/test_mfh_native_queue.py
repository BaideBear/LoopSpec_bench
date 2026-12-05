"""The native GPU qualifier must not preempt or silently replace formal64."""
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / (
    "docs/research/global_speculation_forest/experiments/"
    "20261205-huginn-mfh-native-qualification/driver_native.py")
spec = importlib.util.spec_from_file_location("native_qualification_queue", PATH)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class NativeQueueTests(unittest.TestCase):
    def test_no_gpu_handoff_until_all64_and_controller_exit(self):
        for stage in ("prepared", "actual_inference", "cell_terminal"):
            for alive in (True, False):
                with self.subTest(stage=stage, alive=alive):
                    self.assertEqual(driver.formal_wait_reason(
                        dict(stage=stage, completed_groups=64),
                        controller_live=alive), "formal_panel_live")
        state = dict(stage="complete", completed_groups=64)
        self.assertEqual(driver.formal_wait_reason(state, controller_live=True),
                         "formal_controller_still_exiting")
        self.assertIsNone(driver.formal_wait_reason(state, controller_live=False))

    def test_terminal_failure_or_incomplete_count_never_launches_gpu(self):
        for state in (dict(stage="failed", completed_groups=64),
                      dict(stage="complete_with_failures", completed_groups=64),
                      dict(stage="complete", completed_groups=63)):
            with self.subTest(state=state), self.assertRaises(ValueError):
                driver.formal_wait_reason(state, controller_live=False)


if __name__ == "__main__":
    unittest.main()
