from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, read_json
from bench.recurrent.matrix import CONFIG
from scripts.audit_shared_a800 import A800, audit
import test_recurrent_a800_summary as summary_tests


class A800MatrixAuditTests(TestCase):
    def setUp(self):
        self.config = read_json(CONFIG)
        fixture = summary_tests.A800SummaryTests()
        fixture.setUp()
        self.proof, self.timing = fixture.proof, fixture.timing
        self.config["speculative_methods"] = fixture.methods
        self.config["datasets"] = fixture.datasets
        self.cases, self.records = fixture.cases, fixture.records
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def bundle(self, name, *, complete=True, **overrides):
        proof, timing = deepcopy(self.proof), deepcopy(self.timing)
        common = dict(workload="historical", model="ouro-1.4b", draft=1, gpu=A800,
                      native_packloop_attention=True, model_manifest_sha256="checkpoint",
                      runtime={"sglang": "pinned"}, git_commit="commit")
        common.update(overrides)
        proof["setup"].update(common)
        timing["setup"].update(common)
        if not complete:
            timing["status"] = "running"
            timing["pairs"] = timing["pairs"][:3]
        proof_path = self.root / f"{name}-proof.json"
        proof_bytes = json.dumps(proof).encode()
        proof_path.write_bytes(proof_bytes)
        timing["setup"]["correctness_sha256"] = sha256(proof_bytes).hexdigest()
        timing_path = self.root / f"{name}-timing.json"
        timing_path.write_text(json.dumps(timing))
        return proof_path, timing_path

    def run_audit(self, *bundles, references=None, profile="native-packloop"):
        with patch("scripts.audit_shared_a800.load_cell", return_value=(self.cases, self.records)) as load:
            report = audit(self.config, ROOT, bundles, references or {}, profile=profile)
        return report, load

    def test_empty_matrix_reports_all_84_missing(self):
        report, _ = self.run_audit()
        self.assertEqual((report["status"], report["counts"]["missing"], len(report["cells"])),
                         ("incomplete", 84, 84))

    def test_replays_strict_cell_and_keeps_partial_timing_separate(self):
        full = self.bundle("full")
        partial = self.bundle("partial", workload="independent", complete=False)
        reference = self.root / "expanded.jsonl"
        report, load = self.run_audit(full, partial, references={"ouro-1.4b": reference})
        self.assertEqual(report["counts"], {"ok": 1, "incomplete": 1, "mismatch": 0, "missing": 82})
        self.assertEqual([call.args[-1] for call in load.call_args_list], [None, reference])
        complete, pending = [cell for cell in report["cells"] if cell["status"] != "missing"]
        self.assertEqual((complete["strict_pairs"], pending["strict_pairs"]), (9, 3))
        self.assertNotIn("performance", complete)
        self.assertNotIn("performance", pending)
        self.assertEqual(pending["timing"]["sha256"], sha256(partial[1].read_bytes()).hexdigest())

    def test_rejects_duplicate_wrong_profile_gpu_and_changed_model_runtime(self):
        full = self.bundle("full")
        unified = self.bundle("unified", workload="independent",
                              native_packloop_attention=False, unified_decode_attention=True)
        foreign_gpu = self.bundle("foreign", workload="independent", gpu="not A800")
        other_runtime = self.bundle("other-runtime", workload="independent", runtime={"sglang": "different"})
        for bundle, message in ((full, "duplicate"), (unified, "attention profile"),
                                (foreign_gpu, "not produced"), (other_runtime, "runtime versions")):
            with self.subTest(bundle=bundle), self.assertRaisesRegex(ValueError, message):
                self.run_audit(full, bundle)

    def test_rejects_swapped_correctness_file(self):
        full = self.bundle("full")
        partial = self.bundle("partial", workload="independent")
        with self.assertRaisesRegex(ValueError, "exact correctness artifact"):
            self.run_audit((full[0], partial[1]))
