from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import ROOT, digest, read_json
from bench.recurrent import acceptance, benchmark
from bench.recurrent.a800_summary import summarize_cell
from bench.recurrent.cell_checkpoint import CellCheckpoint
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor


class A800SummaryTests(TestCase):
    def setUp(self):
        self.methods, self.datasets = ["wavefront"], ["gsm8k", "math500"]
        self.cases = [("gsm8k:0",) * 2, ("gsm8k:1",) * 2, ("math500:0",) * 2]
        self.records = {case[0]: ((i, 6), (0, 1, 2)) for i, case in enumerate(self.cases)}
        setup = dict(methods=self.methods, batch=2, tokens=3, repeats=3, comparison="shared_ar",
                     cases_sha256=digest(self.cases), case_count=len(self.cases), gpu_uuid="gpu-a")
        self.proof = dict(kind=acceptance.KIND, schema_version=acceptance.SCHEMA_VERSION, status="ok",
                          setup=acceptance.correctness_setup(setup), cases=[],
                          passed_cases_by_arm=dict(ar=3, wavefront=3))
        self.timing = dict(schema_version=2, status="ok", setup=dict(
            setup, mode="formal_paired_timing", correctness_sha256="verified",
            method_implementations=benchmark.timing_implementations(self.methods),
        ), pairs=[])
        runtime = Runtime(OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7)), 2, 64)
        for index, case in enumerate(self.cases, 1):
            reqs = [Request(f"{key}/{i}", self.records[key][0], 3) for i, key in enumerate(case)]
            targets = [self.records[key][1] for key in case]
            check = dict(samples=case, arms={})
            benchmark.run_correctness_case(runtime, reqs, targets, self.methods, 1, lambda: None, check)
            self.proof["cases"].append(check)
            for repeat, factor in enumerate((10, 1, 2)):
                measured = benchmark.run_pair(runtime, reqs, targets, "wavefront", 1, repeat, lambda: None,
                                               lambda: 20, lambda: None, require_full_batch=True, formal=True)
                for arm, scale in (("ar", 2), ("wavefront", 1)):
                    p = measured["arms"][arm]
                    p["batch_seconds"] = index * factor * scale
                    p["decode_seconds"] = p["batch_seconds"] / 2
                    for row in p["requests"]:
                        row.update(ttft_seconds=0.1 * scale, tpot_seconds=0.05 * scale)
                self.timing["pairs"].append(dict(samples=case, **measured))
        self.proof, self.timing = json.loads(json.dumps((self.proof, self.timing)))

    def summary(self, timing=None, proof=None, checksum="verified"):
        return summarize_cell(
            self.timing if timing is None else timing, self.proof if proof is None else proof, checksum,
            self.cases, self.records, self.methods, self.datasets, draws=100,
        )

    def test_full_cell_reports_grouped_paired_throughput_and_latency(self):
        report = self.summary()
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["strict_pairs"], 9)
        gsm, math = report["results"]
        self.assertEqual(gsm["performance"]["speedup"]["batch"], {"value": 2, "ci95": [2, 2]})
        self.assertEqual(math["performance"]["speedup"]["decode"], {"value": 2, "ci95": None})
        self.assertEqual(gsm["performance"]["arms"]["method"]["tokens_per_second"], 2)
        self.assertAlmostEqual(gsm["performance"]["arms"]["ar"]["ttft_ms"], 200)
        self.assertAlmostEqual(gsm["performance"]["arms"]["method"]["tpot_ms"], 50)

    def test_resumed_timing_requires_all_groups_then_preserves_the_summary(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / "timing.json"
            header = {k: self.timing[k] for k in ("schema_version", "setup")}
            with CellCheckpoint(path, header, self.cases, timing=True, resume=False).open() as run:
                run.append(self.timing["pairs"][:3])
            partial = self.summary(read_json(path))
            self.assertEqual(partial["observed_pairs"], 3)
            self.assertTrue(all(row["performance"] is None for row in partial["results"]))
            with CellCheckpoint(path, header, self.cases, timing=True, resume=True).open() as run:
                run.append(self.timing["pairs"][3:6])
                run.append(self.timing["pairs"][6:])
                run.finish("ok")
            self.assertEqual(self.summary(read_json(path)), self.summary())

    def test_missing_or_nonexact_repeat_suppresses_all_cell_performance(self):
        timing = deepcopy(self.timing)
        timing["pairs"].pop()
        report = self.summary(timing)
        self.assertEqual((report["status"], report["observed_pairs"]), ("incomplete", 8))
        self.assertTrue(all(r["performance"] is None for r in report["results"]))

    def test_prompt_reuse_requires_evidence_in_correctness_and_timing_arms(self):
        proof, timing = deepcopy(self.proof), deepcopy(self.timing)
        for artifact, field in ((proof, "cases"), (timing, "pairs")):
            artifact["setup"]["arena"] = {"shared_prompt_kv": True}
            for group in artifact[field]:
                for arm in group["arms"].values():
                    arm["reused_prompt_kv_requests"] = 1
        self.assertEqual(self.summary(timing, proof)["status"], "ok")
        proof["cases"][0]["arms"]["ar"]["reused_prompt_kv_requests"] = True
        with self.assertRaisesRegex(ValueError, "lacks the expected prompt KV reuse proof"):
            self.summary(timing, proof)
        proof["cases"][0]["arms"]["ar"]["reused_prompt_kv_requests"] = 1
        del timing["pairs"][0]["arms"]["wavefront"]["reused_prompt_kv_requests"]
        with self.assertRaisesRegex(ValueError, "Timed pair lacks the expected prompt KV reuse proof"):
            self.summary(timing, proof)

        timing = deepcopy(self.timing)
        timing["pairs"][-1]["arms"]["wavefront"]["requests"][0]["output_sha256"] = "changed"
        report = self.summary(timing)
        self.assertEqual((report["status"], report["strict_pairs"]), ("mismatch", 8))
        self.assertTrue(all(r["performance"] is None for r in report["results"]))

    def test_rejects_duplicate_pair_wrong_order_split_batch_and_unbound_proof(self):
        for change, error in (
            (lambda t: t["pairs"].append(t["pairs"][0]), "duplicate timed pair"),
            (lambda t: t["pairs"][0]["order"].reverse(), "does not alternate"),
            (lambda t: t["pairs"][0]["arms"]["ar"].update(max_forward_requests=1), "full-batch"),
            (lambda t: t["pairs"][0]["arms"]["ar"].update(decode_seconds=0), "invalid batch timing"),
        ):
            timing = deepcopy(self.timing)
            change(timing)
            with self.assertRaisesRegex(ValueError, error):
                self.summary(timing)
        with self.assertRaisesRegex(ValueError, "exact correctness artifact"):
            self.summary(checksum="other")
        with self.assertRaisesRegex(ValueError, "formal shared-AR timing"):
            self.summary(dict(schema_version=2, status="ok", setup={"backend": "historical_eager"}))
        proof = deepcopy(self.proof)
        proof["setup"]["gpu_uuid"] = "gpu-b"
        with self.assertRaisesRegex(ValueError, "gpu_uuid"):
            self.summary(proof=proof)
