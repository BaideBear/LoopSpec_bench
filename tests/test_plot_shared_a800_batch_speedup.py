import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import read_json
from bench.recurrent.matrix import CONFIG
from scripts.plot_shared_a800_batch_speedup import REPORTS, load_batch, series_segments


class SharedA800BatchPlotTests(TestCase):
    def test_can_read_the_verified_depth_two_summary(self):
        config = read_json(CONFIG)
        data = load_batch(1, config, draft=2)
        depth_one = load_batch(1, config)
        self.assertEqual(data["batch"], 1)
        self.assertNotEqual(data["summary_sha256"], depth_one["summary_sha256"])
        self.assertGreater(data["values"]["loopfill"]["batch"], 1)

    def test_rejects_wrong_depth_and_incomplete_pairing(self):
        config = read_json(CONFIG)
        report = read_json(REPORTS / "native_ouro14_d2_historical_b1_summary.json")
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            path = directory / "native_ouro14_d2_historical_b1_summary.json"
            report["setup"]["draft"] = 1
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Not an eligible historical summary"):
                load_batch(1, config, directory, draft=2)
            report["setup"]["draft"] = 2
            report["strict_pairs"] -= 1
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Incomplete pairing"):
                load_batch(1, config, directory, draft=2)

    def test_does_not_connect_across_a_missing_batch_or_source_change(self):
        rows = [dict(batch=batch, execution_source=source)
                for batch, source in ((1, "a"), (2, "a"), (8, "a"), (16, "b"), (32, "b"))]
        result = series_segments(rows, [1, 2, 4, 8, 16, 32, 64])
        self.assertEqual([[row["batch"] for row in segment] for segment in result], [[1, 2], [8], [16, 32]])
