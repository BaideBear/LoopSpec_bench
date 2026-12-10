from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.archive_forest_groups import read_sealed
from scripts.probe_mfh_native_load import bound_writers


class NativeLoadProbeTests(TestCase):
    def test_external_probe_root_roundtrips_common_seal_and_blocks_escape(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "owned"
            write, seal = bound_writers(root)
            payload = dict(status="准备完毕", timed_executions=0, source="native")
            for name in ("binding.json", "slot-00/result.json.gz"):
                path = root / name
                seal(path, payload)
                self.assertEqual(read_sealed(path), payload)
            with self.assertRaisesRegex(ValueError, "escapes"):
                write(root.parent / "foreign.json", payload)
