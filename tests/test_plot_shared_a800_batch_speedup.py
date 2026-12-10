import csv
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import read_json
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_single_pass_a800 import REPORT_KIND
from scripts.plot_shared_a800_batch_speedup import (
    METHODS, REPORTS, load_batch, load_rerun, load_single_pass, series_segments,
)


class SharedA800BatchPlotTests(TestCase):
    def test_single_pass_binds_coverage_and_does_not_bridge_a_method_mismatch(self):
        config = read_json(CONFIG)
        rates = dict(tokens_per_second=10.0, decode_tokens_per_second=20.0)
        timing = dict(tokens_per_second=20.0, decode_tokens_per_second=50.0)
        ratios = dict(tokens_per_second=2.0, decode_tokens_per_second=2.5)
        report = dict(kind=REPORT_KIND, schema_version=2, matrix_sha256=sha256_file(CONFIG),
                      profile="native-packloop", cells=[])
        for batch in config["batch_sizes"]:
            cell = dict(batch=batch, model="ouro-1.4b", draft=1, workload="historical", status="missing")
            report["cells"].append(cell)
            if batch not in (1, 2, 4, 8):
                continue
            cell.update(
                status="accepted", accepted_methods=len(METHODS), gpu_uuid="GPU-a" if batch < 8 else "GPU-b",
                timing_sha256="timing", receipt_sha256="receipt", execution_source="source",
                execution_environment="env-gpu-a" if batch < 8 else "env-gpu-b",
                summary=dict(timed_cases=15, ar_executions=15, shared_ar=rates, methods={
                    name: dict(matched_cases=15, timing=timing, speedup=ratios) for name in METHODS
                }),
            )
            if batch == 2:
                cell.update(status="mismatch", accepted_methods=len(METHODS) - 1)
                cell["summary"]["methods"]["loopfill"].update(matched_cases=14, speedup=None)
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "coverage.json"

            def load(document, batches=None):
                path.write_text(json.dumps(document))
                return load_single_pass(config, batches or config["batch_sizes"], path, sha256_file(path))

            data = load(report)
            self.assertEqual([r["batch"] for r in data], [1, 2, 4, 8])
            self.assertNotIn("loopfill", data[1]["values"])
            self.assertEqual(data[0]["values"]["loopfill"], {"batch": 2.0, "decode": 2.5})
            for method, expected in (("loopfill", [[1], [4], [8]]), ("packloop", [[1, 2, 4], [8]])):
                groups = series_segments(data, config["batch_sizes"], method=method)
                self.assertEqual([[r["batch"] for r in group] for group in groups], expected)
            with self.assertRaisesRegex(ValueError, "No accepted"):
                load(report, [64])
            with self.assertRaisesRegex(ValueError, "digest differs"):
                load_single_pass(config, [1], path, "bad")
            wrong = deepcopy(report)
            wrong["cells"][0]["summary"]["methods"]["loopfill"]["speedup"]["tokens_per_second"] = 9.0
            with self.assertRaisesRegex(ValueError, "throughput"):
                load(wrong)

    def test_can_read_the_verified_depth_two_summary(self):
        config = read_json(CONFIG)
        data = load_batch(1, config, draft=2)
        depth_one = load_batch(1, config)
        self.assertEqual(data["batch"], 1)
        self.assertNotEqual(data["summary_sha256"], depth_one["summary_sha256"])
        self.assertGreater(data["values"]["loopfill"]["batch"], 1)

    def test_independent_curve_uses_its_own_mixed64_quota(self):
        config = read_json(CONFIG)
        rates = dict(tokens_per_second=10.0, decode_tokens_per_second=20.0)
        ratios = dict.fromkeys(rates, 1.0)
        rows = [dict(batch=batch, model="ouro-1.4b", draft=1, workload="independent", status="missing")
                for batch in config["batch_sizes"]]
        for cell, count in ((rows[0], 10), (rows[-1], 6)):
            cell.update(status="accepted", accepted_methods=len(METHODS), gpu_uuid="GPU-a",
                        timing_sha256="timing", receipt_sha256="receipt", execution_source="source",
                        execution_environment="env", summary=dict(timed_cases=count, ar_executions=count,
                            shared_ar=rates, methods={name: dict(matched_cases=count, timing=rates, speedup=ratios)
                                                       for name in METHODS}))
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "coverage.json"
            report = dict(kind=REPORT_KIND, schema_version=2, matrix_sha256=sha256_file(CONFIG),
                          profile="native-packloop", mixed64_plan_sha256="a" * 64, cells=rows)

            def load(workload):
                path.write_text(json.dumps(report))
                return load_single_pass(config, config["batch_sizes"], path, sha256_file(path), workload=workload)

            self.assertEqual([(r["batch"], r["timed_cases"]) for r in load("independent")], [(1, 10), (64, 6)])
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                load("historical")
            rows[-1]["summary"]["timed_cases"] = 9
            with self.assertRaisesRegex(ValueError, "Incomplete single-pass"):
                load("independent")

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

    def test_rerun_chart_uses_sealed_timing_and_keeps_archived_batches_separate(self):
        config = read_json(CONFIG)
        batch_one = REPORTS / "native_ouro14_historical_b1_rerun_summary.json"
        point = load_batch(1, config, summary=batch_one)
        seal = dict(kind="shared_a800_matrix_coverage", schema_version=3, matrix_sha256=sha256_file(CONFIG),
                    attention_profile="native-packloop",
                    execution_source_by_model={"ouro-1.4b": point["execution_source"]}, cells=[
                        dict(model="ouro-1.4b", workload="historical", draft=1, batch=batch, status="incomplete")
                        for batch in config["batch_sizes"]])
        seal["cells"][0].update(
            status="ok", gpu_uuid=point["gpu_uuid"], commit=point["commit"], baseline="shared_ar",
            timing=dict(sha256=point["timing_sha256"]), expected_pairs=point["pairs"],
            observed_pairs=point["pairs"], strict_pairs=point["pairs"],
        )
        rows = [dict(model="ouro-1.4b", workload="historical", draft=1, batch=1, method=method,
                     acceptance_tier="strict", baseline="shared_ar", gpu_uuid=point["gpu_uuid"],
                     commit=point["commit"], execution_source_sha256=point["execution_source"],
                     timing_sha256=point["timing_sha256"], batch_speedup=m["batch"], decode_speedup=m["decode"])
                for method, m in point["values"].items()]
        with TemporaryDirectory() as scratch:
            coverage = Path(scratch) / "coverage.json"
            overall = coverage.with_name("overall.csv")

            def publish():
                with overall.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                seal["overall_export"] = dict(sha256=sha256_file(overall), rows=len(rows))
                coverage.write_text(json.dumps(seal))
                return sha256_file(coverage)

            digest = publish()
            data = load_rerun(config, [1, 2], coverage, digest, summaries={1: batch_one})
            self.assertEqual([r["series"] for r in data], ["current", "archived"])
            self.assertEqual(data[0]["values"], point["values"])
            forced_same_fingerprint = dict(data[1], execution_source=data[0]["execution_source"],
                                           execution_environment=data[0]["execution_environment"])
            self.assertEqual(series_segments([data[0], forced_same_fingerprint], [1, 2]),
                             [[data[0]], [forced_same_fingerprint]])
            with self.assertRaisesRegex(ValueError, "does not match its accepted timing"):
                load_rerun(config, [1, 2], coverage, digest)
            with self.assertRaisesRegex(ValueError, "strictly accepted chart tiers"):
                load_rerun(config, [1, 2], coverage, digest, summaries={1: batch_one, 2: batch_one})
            with self.assertRaisesRegex(ValueError, "pinned native-PackLoop"):
                load_rerun(config, [1], coverage, sha256(b"wrong coverage").hexdigest(), summaries={1: batch_one})
            overall.write_bytes(overall.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "export differs from the coverage seal"):
                load_rerun(config, [1], coverage, digest, summaries={1: batch_one})
            rows[0]["batch_speedup"] *= 1.1
            with self.assertRaisesRegex(ValueError, "differs from pooled paired timing"):
                load_rerun(config, [1], coverage, publish(), summaries={1: batch_one})
