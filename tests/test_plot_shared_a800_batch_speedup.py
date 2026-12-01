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
        rows = [dict(batch=batch, execution_source=source, execution_environment="fixed")
                for batch, source in ((1, "a"), (2, "a"), (8, "a"), (16, "b"), (32, "b"))]
        result = series_segments(rows, [1, 2, 4, 8, 16, 32, 64])
        self.assertEqual([[row["batch"] for row in segment] for segment in result], [[1, 2], [8], [16, 32]])

    def test_same_source_does_not_connect_across_runtime_or_attention_changes(self):
        config = read_json(CONFIG)
        left = load_batch(1, config)
        path = REPORTS / "native_ouro14_historical_b2_summary.json"
        unmodified = load_batch(2, config)
        self.assertEqual(series_segments([left, unmodified], [1, 2]), [[left, unmodified]])
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            for scope, key, changed in (
                (("runtime",), "torch", "9.0.0"),
                (("packloop_adaptive", "calibration_identity"), "backend_sha256", "0" * 64),
                (("packloop_adaptive", "calibration_identity"), "cuda", "99.0"),
                ((), "model_manifest_sha256", "1" * 64),
            ):
                with self.subTest(scope=scope, key=key):
                    report = read_json(path)
                    target = report["setup"]
                    for name in scope:
                        target = target[name]
                    target[key] = changed
                    (directory / path.name).write_text(json.dumps(report))
                    right = load_batch(2, config, directory)
                    self.assertEqual(right["execution_source"], left["execution_source"])
                    self.assertNotEqual(right["execution_environment"], left["execution_environment"])
                    self.assertEqual(right["values"], unmodified["values"])
                    self.assertEqual(series_segments([left, right], [1, 2]), [[left], [right]])

    def test_rejects_unrecorded_runtime_and_other_accelerator(self):
        config = read_json(CONFIG)
        path = REPORTS / "native_ouro14_historical_b1_summary.json"
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            for key, value, message in (
                ("runtime", {}, "Missing runtime or attention engine provenance"),
                ("gpu", "NVIDIA H100", "Not an eligible historical summary"),
            ):
                with self.subTest(key=key):
                    report = read_json(path)
                    report["setup"][key] = value
                    (directory / path.name).write_text(json.dumps(report))
                    with self.assertRaisesRegex(ValueError, message):
                        load_batch(1, config, directory)
