from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, read_json, write_json
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import CONFIG, planned_cells, sha256_file
from scripts.refresh_a800_timing_seals import refresh
import test_audit_a800_drift_collection as drift_tests
import test_audit_shared_a800 as matrix_tests


class RefreshA800TimingSealsTests(TestCase):
    def run_refresh(self, root, *, fault=None):
        config = read_json(CONFIG)
        rows = [dict(cell, status="missing") for cell in planned_cells(config)]
        strict = next(row for row in rows if row["model"] == "ouro-1.4b" and row["workload"] == "historical")
        drift = next(row for row in rows if row["model"] == "huginn-3.5b" and row["workload"] == "historical")
        paths = [(root / (name + ".json.gz")).resolve() for name in ("strict", "drift", "new-strict", "new-drift")]
        for path, setup, count in zip(paths, (strict, drift, strict, drift), (2, 2, 4, 4), strict=True):
            write_json(path, dict(setup=setup, count=count))

        def descriptor(path):
            return dict(path=str(path), sha256=sha256_file(path))

        proof = root / "proof.json"
        write_json(proof, {})
        strict.update(status="incomplete", timing=descriptor(paths[0]), correctness=descriptor(proof),
                      observed_pairs=2, expected_pairs=6)
        drift.update(status="drift_pending", drift_timing=descriptor(paths[1]), replay_sources=[],
                     observed_pairs=2, expected_pairs=6)
        previous = dict(kind="shared_a800_matrix_coverage", schema_version=3, matrix_sha256=sha256_file(CONFIG),
                        attention_profile="native-packloop", cells=rows)
        sources = paths[2:]
        if fault == "changed_artifact":
            write_json(proof, dict(changed=True))
        if fault == "duplicate_unchanged":
            sources = [paths[0], paths[0]]
        if fault == "accepted":
            strict["status"] = "ok"
        out = root / "sealed"
        with patch("scripts.refresh_a800_timing_seals.audit",
                   return_value=dict(previous, performance_rows=[])) as audit:
            if fault:
                error = "artifact digest" if fault == "changed_artifact" else "registered live timing"
                with self.assertRaisesRegex(ValueError, error):
                    refresh(config, root, previous, sources, out, {})
                self.assertFalse((out / "overall.csv").exists())
                self.assertFalse((out / "coverage.json").exists())
                audit.assert_not_called()
                return
            refreshed = refresh(config, root, previous, sources, out, {})
            kwargs = audit.call_args.kwargs
            [(strict_seal, strict_prior)] = kwargs["strict_prefixes"].items()
            [(drift_seal, drift_prior)] = kwargs["drift_prefixes"].items()
            self.assertEqual((strict_prior, drift_prior), tuple(paths[:2]))
            self.assertEqual((strict_seal.parent, drift_seal.parent), (out, out))
            self.assertEqual(strict_seal.read_bytes(), paths[2].read_bytes())
            self.assertEqual(drift_seal.read_bytes(), paths[3].read_bytes())
            self.assertEqual(audit.call_args.args[2], [(proof, strict_seal)])
            self.assertEqual(kwargs["drift_cells"], [(drift_seal, [])])
            self.assertEqual(refreshed["overall_export"]["rows"], 0)
            self.assertEqual(read_json(out / "coverage.json"), refreshed)

    def test_passes_active_replacements_and_pinned_prefixes_to_matrix_audit(self):
        with TemporaryDirectory(dir=ROOT) as root:
            self.run_refresh(Path(root))

    def test_rejects_modified_prior_proof_duplicate_source_or_completed_cell(self):
        for fault in ("changed_artifact", "duplicate_unchanged", "accepted"):
            with TemporaryDirectory(dir=ROOT) as root, self.subTest(fault=fault):
                self.run_refresh(Path(root), fault=fault)

    def test_registers_first_checkpoint_and_waits_for_terminal_receipt(self):
        fixture = matrix_tests.A800MatrixAuditTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        config, root = fixture.config, fixture.root
        proof, fixture_timing = fixture.bundle("full")
        terminal = read_json(fixture_timing)
        live = dict(terminal, status="running", completed_cases=len(fixture.cases))
        source = root / "timing.json.gz"
        with patch("scripts.audit_shared_a800.load_cell", return_value=(fixture.cases, fixture.records)), \
                patch("bench.common.ROOT", root.resolve()):
            write_json(source, dict(live, checkpoint_sha256=_payload_digest(live)))
            empty, _ = fixture.run_audit()
            registered = refresh(config, root, empty, [], root / "registered", {}, new_strict=[(proof, source)])
            review, = [cell for cell in registered["cells"] if cell["status"] != "missing"]
            self.assertEqual((review["status"], review["observed_pairs"], review["expected_pairs"]),
                             ("incomplete", 9, 9))
            self.assertEqual(registered["overall_export"]["rows"], 0)
            self.assertEqual(Path(review["correctness"]["path"]).read_bytes(), proof.read_bytes())
            self.assertEqual(Path(review["timing"]["path"]).read_bytes(), source.read_bytes())
            with self.assertRaisesRegex(ValueError, "unregistered"):
                refresh(config, root, registered, [], root / "duplicate", {}, new_strict=[(proof, source)])

            write_json(source, terminal)
            complete = refresh(config, root, registered, [source], root / "finished", {})
            result, = [cell for cell in complete["cells"] if cell["status"] != "missing"]
            self.assertEqual((complete["accepted_cells"], complete["overall_export"]["rows"]), (1, 1))
            self.assertEqual(result["sealed_prefix"]["appended_pairs"], 0)
            self.assertEqual(result["sealed_prefix"]["sha256"], review["timing"]["sha256"])

            terminal["pairs"][0]["arms"]["ar"]["batch_seconds"] += 1
            write_json(source, terminal)
            with self.assertRaisesRegex(ValueError, "sealed prefix"):
                refresh(config, root, registered, [source], root / "rewritten", {})

    def test_drift_admission_does_not_certify_a_finished_collection(self):
        fixture = drift_tests.DriftCollectionTests()
        _, timing, cases, records = fixture.two_seals()
        timing["setup"].update(native_packloop_attention=True, dtype="bfloat16", runtime={"sglang": "pinned"},
                               model_manifest_sha256="checkpoint", git_commit="commit")
        config = read_json(CONFIG)
        config.update(speculative_methods=timing["setup"]["methods"], datasets=["gsm8k"])
        with TemporaryDirectory(dir=ROOT) as root, \
                patch("scripts.audit_shared_a800.load_cell", return_value=(cases, records)):
            root = Path(root).resolve()
            source = root / "drift.json.gz"
            write_json(source, timing)
            empty = matrix_tests.audit(config, root, [], {}, profile="native-packloop")
            report = refresh(config, root, empty, [], root / "registered", {}, new_drift=[source])
            cell, = [cell for cell in report["cells"] if cell["status"] != "missing"]
            self.assertEqual((cell["status"], cell["observed_pairs"], cell["common_hf_drift_pairs"]),
                             ("drift_pending", 2, 1))
            self.assertEqual((report["accepted_cells"], report["overall_export"]["rows"]), (0, 0))
