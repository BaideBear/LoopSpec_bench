from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, read_json, write_json
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import CONFIG, planned_cells, sha256_file
from scripts.refresh_a800_timing_seals import refresh, verify_preflight_promotion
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

    def test_finalizes_registered_strict_cell_with_pipeline_and_preserved_prefix(self):
        fixture = matrix_tests.A800MatrixAuditTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        directory, state = fixture.pipeline()
        root, config = fixture.root.resolve(), fixture.config
        proof, terminal_path = directory / "correctness.json", directory / "timing.json.gz"
        terminal = read_json(terminal_path)
        source = root / "live.json.gz"

        def register(name, *, alter_pair=False):
            pairs = deepcopy(terminal["pairs"][:3])
            if alter_pair:
                pairs[0]["arms"]["ar"]["batch_seconds"] += 1
            live = dict(terminal, status="running", completed_cases=1, pairs=pairs)
            write_json(source, dict(live, checkpoint_sha256=_payload_digest(live)))
            empty, _ = fixture.run_audit()
            return refresh(config, root, empty, [], root / name, {}, new_strict=[(proof, source)])

        with patch("bench.common.ROOT", root), \
                patch("scripts.audit_shared_a800.load_cell", return_value=(fixture.cases, fixture.records)):
            previous = register("registered")
            old, = [cell for cell in previous["cells"] if cell["status"] == "incomplete"]
            self.assertEqual(previous["overall_export"]["rows"], 0)
            receipt = directory / "pipeline.json"
            summary = directory / "summary.json"
            original_bytes = summary.read_bytes()
            write_json(receipt, dict(state, status="running", stage="timing"))
            with self.assertRaisesRegex(ValueError, "complete, sealed strict timing pipeline"):
                refresh(config, root, previous, [], root / "still-running", {}, finalize_strict=[directory])
            write_json(receipt, state)
            with self.assertRaisesRegex(ValueError, "registered incomplete strict cell"):
                refresh(config, root, previous, [terminal_path], root / "duplicate-final", {},
                        finalize_strict=[directory])

            wrong = register("wrong-prefix", alter_pair=True)
            with self.assertRaisesRegex(ValueError, "preserved sealed prefix"):
                refresh(config, root, wrong, [], root / "rewritten-final", {}, finalize_strict=[directory])
            summary.write_bytes(original_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "summary digest mismatch"):
                refresh(config, root, previous, [], root / "altered-final", {}, finalize_strict=[directory])
            summary.write_bytes(original_bytes)

            proof_bytes = proof.read_bytes()
            proof.write_bytes(proof_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "changed the registered correctness proof"):
                refresh(config, root, previous, [], root / "altered-proof", {}, finalize_strict=[directory])
            proof.write_bytes(proof_bytes)
            result = refresh(config, root, previous, [], root / "final", {}, finalize_strict=[directory])
            accepted, = [cell for cell in result["cells"] if cell["status"] == "ok"]
            self.assertEqual((result["accepted_cells"], result["overall_export"]["rows"]), (1, 1))
            self.assertEqual(accepted["sealed_prefix"]["sha256"], old["timing"]["sha256"])
            self.assertEqual(accepted["sealed_prefix"]["appended_strict_pairs"], 6)
            self.assertEqual(accepted["pipeline"]["summary_sha256"], sha256_file(summary))
            self.assertEqual(accepted["pipeline"]["sha256"], sha256_file(receipt))
            self.assertEqual(accepted["timing"]["sha256"], sha256_file(terminal_path))
            carried = refresh(config, root, result, [], root / "carried", {})
            self.assertIn(accepted, carried["cells"])
            empty, _ = fixture.run_audit()
            completed = refresh(config, root, empty, [], root / "new-pipeline", {},
                                new_strict_pipelines=[directory])
            published, = [cell for cell in completed["cells"] if cell["status"] == "ok"]
            self.assertEqual(published, {k: v for k, v in accepted.items() if k != "sealed_prefix"})
            with self.assertRaisesRegex(ValueError, "unregistered frozen cell"):
                refresh(config, root, result, [], root / "reregister", {}, new_strict_pipelines=[directory])
            write_json(receipt, dict(state, status="running", stage="timing"))
            with self.assertRaisesRegex(ValueError, "complete, sealed strict timing pipeline"):
                refresh(config, root, empty, [], root / "register-running", {}, new_strict_pipelines=[directory])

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

    def test_binds_terminal_drift_pipeline_without_waiving_attribution(self):
        early, terminal, cases, records = drift_tests.DriftCollectionTests().two_seals()
        config = read_json(CONFIG)
        config.update(speculative_methods=terminal["setup"]["methods"], datasets=["gsm8k"])
        setup = terminal["setup"]
        setup.update(native_packloop_attention=True, dtype="bfloat16", runtime={"sglang": "pinned"},
                     model_manifest_sha256="checkpoint", git_commit="commit", matrix_sha256=sha256_file(CONFIG))
        early["setup"] = deepcopy(setup)
        early["checkpoint_sha256"] = _payload_digest({k: v for k, v in early.items() if k != "checkpoint_sha256"})
        manifest = {k: setup[k] for k in ("git_commit", "matrix_sha256", "code_sha256")}
        manifest.update(gpu_uuid="GPU-" + setup["gpu_uuid"], steps=[["drift-timing", "bench", []]])
        with TemporaryDirectory(dir=ROOT) as root, \
                patch("scripts.audit_shared_a800.load_cell", return_value=(cases, records)):
            root = Path(root).resolve()
            live = root / "live.json.gz"
            directory = root / "pipeline"
            directory.mkdir()
            source, receipt = directory / "drift-timing.json.gz", directory / "pipeline.json"

            def audit(*args, **kwargs):
                return matrix_tests.audit(config, root, [], {}, profile="native-packloop", *args, **kwargs)

            def drift_cell(report):
                cell, = [c for c in report["cells"] if c["status"] != "missing"]
                return cell

            def seal(timing):
                write_json(source, timing)
                state = dict(status="ok", stage=None, manifest=manifest,
                             completed=[dict(name="drift-timing", sha256=sha256_file(source))])
                write_json(receipt, state)
                return state

            write_json(live, early)
            empty = audit()
            previous = refresh(config, root, empty, [], root / "registered", {}, new_drift=[live])
            old = drift_cell(previous)
            state = seal(terminal)
            write_json(receipt, dict(state, status="running", stage="drift-timing"))
            with self.assertRaisesRegex(ValueError, "complete, sealed drift timing"):
                refresh(config, root, previous, [], root / "running", {}, finalize_drift=[directory])
            write_json(receipt, state)
            corrupt = deepcopy(terminal)
            corrupt["pairs"][0]["arms"]["ar"]["batch_seconds"] += 1
            write_json(source, corrupt)
            with self.assertRaisesRegex(ValueError, "timing digest mismatch"):
                refresh(config, root, previous, [], root / "digest", {}, finalize_drift=[directory])
            seal(corrupt)
            with self.assertRaisesRegex(ValueError, "preserved sealed prefix"):
                refresh(config, root, previous, [], root / "rewritten", {}, finalize_drift=[directory])
            self.assertFalse((root / "rewritten" / "coverage.json").exists())
            seal(terminal)

            result = refresh(config, root, previous, [], root / "final", {}, finalize_drift=[directory])
            cell = drift_cell(result)
            self.assertEqual((cell["status"], cell["attribution_status"]), ("drift_pending", "unattributed"))
            self.assertEqual((cell["observed_pairs"], cell["strict_pairs"], cell["common_hf_drift_pairs"]), (2, 1, 1))
            self.assertEqual((result["accepted_cells"], result["overall_export"]["rows"]), (0, 0))
            self.assertEqual(cell["pipeline"], dict(path=str(receipt), sha256=sha256_file(receipt)))
            self.assertEqual(cell["sealed_prefix"]["timing_sha256"], old["drift_timing"]["sha256"])
            self.assertEqual(cell["sealed_prefix"]["appended_pairs"], 1)
            self.assertEqual(drift_cell(refresh(config, root, result, [], root / "carried", {})), cell)
            with self.assertRaisesRegex(ValueError, "registered unbound drift cell"):
                refresh(config, root, result, [], root / "duplicate", {}, finalize_drift=[directory])

            same_path = audit(drift_cells=[(source, [])])
            same = refresh(config, root, same_path, [], root / "same-path", {}, finalize_drift=[directory])
            self.assertEqual(drift_cell(same)["pipeline"], cell["pipeline"])
            self.assertNotIn("sealed_prefix", drift_cell(same))
            seal(corrupt)
            with self.assertRaisesRegex(ValueError, "registered timing was overwritten"):
                refresh(config, root, same_path, [], root / "overwritten", {}, finalize_drift=[directory])

    def test_promotes_ar_preflight_without_releasing_partial_timing(self):
        fixture = matrix_tests.A800MatrixAuditTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        root, config = fixture.root.resolve(), fixture.config
        with patch("bench.common.ROOT", root), \
                patch("scripts.audit_shared_a800.load_cell", return_value=(fixture.cases, fixture.records)):
            proof, timing_path = fixture.bundle("promotion", packloop_adaptive={"calibration_sha256": "pinned"})
            preflight = read_json(proof)
            preflight["kind"] = "shared_a800_ar_preflight"
            preflight["setup"].update(mode="ar_preflight", methods=[], planned_methods=["wavefront"], git_commit="old")
            preflight["setup"].pop("packloop_adaptive")
            preflight["setup"]["code_sha256"]["a800_summary.py"] = "4" * 64
            preflight["passed_cases_by_arm"].pop("wavefront")
            for case in preflight["cases"]:
                case["arms"].pop("wavefront")
            preflight_path = root / "preflight.json"
            write_json(preflight_path, preflight)
            empty, _ = fixture.run_audit()
            with self.assertRaisesRegex(ValueError, "unregistered frozen cell"):
                refresh(config, root, empty, [], root / "duplicate-preflight", {},
                        new_ar_passed=[preflight_path, preflight_path])
            with self.assertRaisesRegex(ValueError, "completed preflight"):
                refresh(config, root, empty, [], root / "wrong-kind", {}, new_ar_passed=[proof])
            failed = root / "failed-preflight.json"
            write_json(failed, dict(preflight, status="mismatch"))
            with self.assertRaisesRegex(ValueError, "completed preflight"):
                refresh(config, root, empty, [], root / "not-passed", {}, new_ar_passed=[failed])
            write_json(failed, dict(preflight, cases=preflight["cases"][:-1]))
            with self.assertRaises(ValueError):
                refresh(config, root, empty, [], root / "incomplete-pass", {}, new_ar_passed=[failed])
            self.assertFalse((root / "incomplete-pass" / "coverage.json").exists())
            previous = refresh(config, root, empty, [], root / "registered-preflight", {},
                               new_ar_passed=[preflight_path])
            old, = [c for c in previous["cells"] if c["status"] == "ar_passed"]
            sealed = Path(old["evidence"]["path"])
            self.assertNotEqual(sealed, preflight_path)
            self.assertEqual(sealed.read_bytes(), preflight_path.read_bytes())
            self.assertEqual((previous["accepted_cells"], previous["overall_export"]["rows"]), (0, 0))
            write_json(preflight_path, dict(preflight, modified=True))
            timing = read_json(timing_path)
            live = root / "timing.json.gz"
            partial = dict(timing, status="running", completed_cases=1, pairs=timing["pairs"][:3])
            write_json(live, dict(partial, checkpoint_sha256=_payload_digest(partial)))
            with self.assertRaisesRegex(ValueError, "unregistered"):
                refresh(config, root, previous, [], root / "implicit", {}, new_strict=[(proof, live)])
            report = refresh(config, root, previous, [], root / "promoted", {}, promote_ar_passed=[(proof, live)])
            promoted, = [c for c in report["cells"] if c["status"] == "incomplete"]
            self.assertEqual(promoted["ar_preflight"], old["evidence"])
            self.assertEqual((report["accepted_cells"], report["overall_export"]["rows"]), (0, 0))
            write_json(live, timing)
            final = refresh(config, root, report, [live], root / "finished", {})
            accepted, = [c for c in final["cells"] if c["status"] == "ok"]
            self.assertEqual(accepted["ar_preflight"], old["evidence"])
            self.assertEqual((final["accepted_cells"], final["overall_export"]["rows"]), (1, 1))
            proof_contents = read_json(proof)
            for mutate, error in (
                (lambda p: p["setup"].update(gpu_uuid="another-a800"), "setup differs"),
                (lambda p: p["setup"]["arena"].update(shared_prompt_kv=True), "setup differs"),
                (lambda p: p["setup"]["code_sha256"].update({"benchmark.py": "5" * 64}), "setup differs"),
                (lambda p: p["setup"].update(planned_methods=["copyloop"]), "same planned methods"),
                (lambda p: p["cases"][0]["arms"]["ar"]["requests"][0].update(output_sha256="0" * 64),
                 "request evidence differs"),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    changed = deepcopy(preflight)
                    mutate(changed)
                    verify_preflight_promotion(changed, proof_contents)
            write_json(sealed, dict(preflight, modified=True))
            with self.assertRaisesRegex(ValueError, "Previous artifact digest differs"):
                refresh(config, root, report, [live], root / "modified-preflight", {})
