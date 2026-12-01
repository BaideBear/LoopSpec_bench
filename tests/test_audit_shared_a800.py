from copy import deepcopy
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest, read_json
from bench.recurrent.a800_summary import summarize_cell
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import CONFIG
from scripts.audit_shared_a800 import A800, _overall_rows, audit, main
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
                      dtype="float16",
                      arena=dict(layout="rectangular", shared_prompt_kv=False),
                      runtime={"sglang": "pinned"}, git_commit="commit",
                      code_sha256={"benchmark.py": "1" * 64, "sglang_compat.py": "2" * 64,
                                   "a800_summary.py": "3" * 64})
        common.update(overrides)
        proof["setup"].update(common)
        timing["setup"].update(common)
        proof_path = self.root / f"{name}-proof.json"
        proof_bytes = json.dumps(proof).encode()
        proof_path.write_bytes(proof_bytes)
        timing["setup"]["correctness_sha256"] = sha256(proof_bytes).hexdigest()
        if not complete:
            timing.update(status="running", pairs=timing["pairs"][:3], completed_cases=1)
            timing["checkpoint_sha256"] = _payload_digest(timing)
        timing_path = self.root / f"{name}-timing.json"
        timing_path.write_text(json.dumps(timing))
        return proof_path, timing_path

    def run_audit(self, *bundles, references=None, profile="native-packloop", checks=(), pipelines=(),
                  strict_prefixes=(), check_prefixes=()):
        with patch("scripts.audit_shared_a800.load_cell", return_value=(self.cases, self.records)) as load:
            report = audit(self.config, ROOT, bundles, references or {}, profile=profile,
                           checks=checks, pipelines=pipelines, strict_prefixes=strict_prefixes,
                           check_prefixes=check_prefixes)
        return report, load

    def pipeline(self, *, managed_calibration=True, managed_width=False):
        directory = self.root / "sealed"
        directory.mkdir()
        paths = {
            "calibration": (directory if managed_calibration else self.root) / "calibration.json",
            "width": (directory if managed_width else self.root) / "width.json",
        }
        paths["calibration"].write_text('{"calibration":true}')
        paths["width"].write_text('{"width":true}')
        packloop = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
        proof_path, timing_path = self.bundle(
            "pipeline", matrix_sha256="matrix",
            packloop_adaptive={"calibration_sha256": packloop["calibration"], "width_sweep_sha256": packloop["width"]},
        )
        proof_sha = sha256(proof_path.read_bytes()).hexdigest()
        compressed = gzip.compress(timing_path.read_bytes())
        timing_sha = sha256(compressed).hexdigest()
        timing = read_json(timing_path)
        setup = timing["setup"]
        summary = summarize_cell(timing, read_json(proof_path), proof_sha, self.cases, self.records,
                                 self.config["speculative_methods"], self.config["datasets"])
        (directory / "correctness.json").write_bytes(proof_path.read_bytes())
        (directory / "timing.json.gz").write_bytes(compressed)
        (directory / "summary.json").write_text(json.dumps(dict(summary, timing_sha256=timing_sha)))
        managed = {name: path for name, path in paths.items() if path.parent == directory}
        names = (*managed, "correctness", "timing", "summary")
        args = ["--packloop-calibration", str(paths["calibration"]),
                "--packloop-width-sweep", str(paths["width"])]
        state = dict(status="ok", stage=None, manifest=dict(
            steps=[[name, "module", list(args) if name in ("timing", "correctness") else []] for name in names],
            gpu_uuid="GPU-" + setup["gpu_uuid"],
            git_commit=setup["git_commit"], matrix_sha256=setup["matrix_sha256"], code_sha256=setup["code_sha256"],
            inputs={str(path): packloop[name] for name, path in paths.items() if name not in managed},
        ), completed=[dict(name=name, sha256=stored) for name, stored in zip(
            names, (*(packloop[name] for name in managed), proof_sha, timing_sha,
                    sha256((directory / "summary.json").read_bytes()).hexdigest()), strict=True,
        )])
        (directory / "pipeline.json").write_text(json.dumps(state))
        return directory, state

    def test_audits_pipeline_and_rejects_a_resealed_inaccurate_summary(self):
        directory, state = self.pipeline()
        report, _ = self.run_audit(pipelines=(directory,))
        cell, = (cell for cell in report["cells"] if cell["status"] == "ok")
        self.assertEqual(cell["pipeline"]["summary_sha256"], state["completed"][-1]["sha256"])
        summary_path = directory / "summary.json"
        damaged = dict(read_json(summary_path), strict_pairs=0)
        summary_path.write_text(json.dumps(damaged))
        with self.assertRaisesRegex(ValueError, "summary digest mismatch"):
            self.run_audit(pipelines=(directory,))
        state["completed"][-1]["sha256"] = sha256(summary_path.read_bytes()).hexdigest()
        (directory / "pipeline.json").write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "summary differs from recomputed"):
            self.run_audit(pipelines=(directory,))

    def test_rejects_active_and_wrong_gpu_pipelines(self):
        directory, state = self.pipeline()
        pipeline_path = directory / "pipeline.json"
        pipeline_path.write_text(json.dumps(dict(state, status="running", stage="timing")))
        with self.assertRaisesRegex(ValueError, "complete, sealed strict timing pipeline"):
            self.run_audit(pipelines=(directory,))
        state["manifest"]["gpu_uuid"] = "GPU-wrong"
        pipeline_path.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "identity differs"):
            self.run_audit(pipelines=(directory,))

    def test_rejects_different_code_or_calibration_in_strict_pipeline(self):
        directory, state = self.pipeline()
        receipt = directory / "pipeline.json"
        for field, error in (
            ("code", "identity differs"),
            ("external width", "width digest differs"),
            ("different arguments", "correctness and timing used different PackLoop width"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                broken = deepcopy(state)
                manifest = broken["manifest"]
                if field == "code":
                    manifest["code_sha256"]["benchmark.py"] = "0" * 64
                elif field == "external width":
                    manifest["inputs"][str(self.root / "width.json")] = "0" * 64
                else:
                    next(args for stage, _, args in manifest["steps"] if stage == "correctness")[-1] += ".other"
                receipt.write_text(json.dumps(broken))
                self.run_audit(pipelines=(directory,))

        # Even if a replacement calibration is resealed, it cannot stand in
        # for the calibration hash recorded by the benchmark itself.
        calibration = directory / "calibration.json"
        calibration.write_text("{}")
        state["completed"][0]["sha256"] = sha256(calibration.read_bytes()).hexdigest()
        receipt.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "calibration digest differs"):
            self.run_audit(pipelines=(directory,))

    def test_accepts_external_calibration_and_pipeline_generated_width(self):
        directory, _ = self.pipeline(managed_calibration=False, managed_width=True)
        report, _ = self.run_audit(pipelines=(directory,))
        self.assertEqual(report["counts"]["ok"], 1)

    def test_empty_matrix_reports_all_84_missing(self):
        report, _ = self.run_audit()
        self.assertEqual((report["status"], report["counts"]["missing"], len(report["cells"])),
                         ("incomplete", 84, 84))

    def test_replays_strict_cell_and_keeps_partial_timing_separate(self):
        full = self.bundle("full")
        partial = self.bundle("partial", workload="independent", complete=False)
        reference = self.root / "expanded.jsonl"
        report, load = self.run_audit(full, partial, references={"ouro-1.4b": reference})
        self.assertEqual({k: v for k, v in report["counts"].items() if v}, {"ok": 1, "incomplete": 1, "missing": 82})
        self.assertEqual([call.args[-1] for call in load.call_args_list], [None, reference])
        complete, pending = [cell for cell in report["cells"] if cell["status"] != "missing"]
        self.assertEqual((complete["strict_pairs"], pending["strict_pairs"]), (9, 3))
        self.assertNotIn("performance", complete)
        self.assertNotIn("performance", pending)
        self.assertEqual(pending["timing"]["sha256"], sha256(partial[1].read_bytes()).hexdigest())

    def test_csv_releases_only_complete_timings_and_binds_artifact_hashes(self):
        full = self.bundle("full")
        partial = self.bundle("partial", workload="independent", complete=False)
        out = self.root / "audit.json"
        export = self.root / "performance.csv"
        overall_export = self.root / "overall.csv"
        args = ["audit_shared_a800", "--assets", str(self.root), "--profile", "native-packloop",
                "--cell", *map(str, full), "--cell", *map(str, partial), "--output", str(out),
                "--performance-csv", str(export), "--overall-csv", str(overall_export)]
        with (patch("sys.argv", args),
              patch("bench.common.ROOT", self.root.resolve()),
              patch("scripts.audit_shared_a800.read_json", return_value=self.config),
              patch("scripts.audit_shared_a800.load_cell", return_value=(self.cases, self.records))):
            self.assertEqual(main(), 1)
            saved = export.read_bytes()
            with self.assertRaises(SystemExit):
                main()
            self.assertEqual(export.read_bytes(), saved)
        with export.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        report = read_json(out)
        self.assertNotIn("performance_rows", report)
        self.assertEqual(report["performance_export"],
                         dict(path=str(export.resolve()), rows=len(self.config["datasets"]), sha256=sha256(saved).hexdigest()))
        self.assertEqual(report["overall_export"], dict(path=str(overall_export.resolve()), rows=1,
                                                       sha256=sha256(overall_export.read_bytes()).hexdigest()))
        with overall_export.open(newline="") as stream:
            overall, = csv.DictReader(stream)
        self.assertEqual(overall["datasets"], ";".join(self.config["datasets"]))
        self.assertEqual(overall["strict_pairs"], "9")
        self.assertEqual(float(overall["batch_speedup"]), 2.)
        self.assertNotIn("batch_speedup_ci95_lo", overall)
        self.assertEqual({r["dataset"] for r in rows}, set(self.config["datasets"]))
        for row in rows:
            self.assertEqual((row["workload"], row["acceptance_tier"], row["baseline"], row["implementation"]),
                             ("historical", "strict", "shared_ar", "wavefront"))
            self.assertEqual(row["timing_sha256"], sha256(full[1].read_bytes()).hexdigest())
            self.assertEqual(row["execution_source_sha256"], report["execution_source_by_model"]["ouro-1.4b"])
            self.assertEqual(row["kernel_attributed_pairs"], "0")
            self.assertEqual(float(row["batch_speedup"]), 2.0)
            self.assertEqual(float(row["ar_ttft_ms"]), 200.)

    def test_overall_pools_times_with_case_weights_instead_of_averaging_ratios(self):
        bundle = self.bundle("full")
        with patch("scripts.audit_shared_a800.load_cell", return_value=(self.cases, self.records)):
            report = audit(self.config, ROOT, (bundle,), {}, profile="native-packloop", include_performance=True)
        template = report["performance_rows"][0]
        rows = [
            dict(template, dataset="one", cases=1, strict_pairs=3, ar_tokens_per_second=10.,
                 method_tokens_per_second=20., method_ttft_ms=50.),
            dict(template, dataset="two", cases=2, strict_pairs=6, ar_tokens_per_second=10.,
                 method_tokens_per_second=5., method_ttft_ms=200.),
        ]
        overall, = _overall_rows(rows, ("one", "two"))
        self.assertAlmostEqual(overall["batch_speedup"], (1 / 10 + 2 / 10) / (1 / 20 + 2 / 5))
        self.assertEqual((overall["cases"], overall["strict_pairs"], overall["method_ttft_ms"]), (3, 9, 150.))
        with self.assertRaisesRegex(ValueError, "incomplete dataset set"):
            list(_overall_rows(rows[:1], ("one", "two")))
        with self.assertRaisesRegex(ValueError, "different timing provenance"):
            list(_overall_rows([rows[0], dict(rows[1], gpu_uuid="other")], ("one", "two")))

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

    def test_rejects_mixing_kv_layout_or_prompt_reuse_within_one_panel(self):
        rectangular = dict(layout="rectangular", shared_prompt_kv=False, logical_kv_slots=100)
        compact = dict(rectangular, layout="huginn_role_compact")
        huginn = dict(model="huginn-3.5b", draft=8, deterministic=True)
        old = self.bundle("base", arena=rectangular, **huginn)
        for index, conflicting in enumerate((compact, dict(rectangular, shared_prompt_kv=True))):
            new = self.bundle(f"other-{index}", **(huginn | dict(arena=conflicting, draft=4)))
            for bundles, checks in (((old, new), ()), ((old,), (new[0],))):
                with self.subTest(conflicting=conflicting, checks=bool(checks)), \
                        self.assertRaisesRegex(ValueError, "KV layout or prompt KV sharing differs"):
                    self.run_audit(*bundles, checks=checks)

        next_depth = self.bundle("next-depth", **(huginn | dict(
            draft=4, arena=dict(rectangular, logical_kv_slots=200, sglang_memory_fraction=0.86))))
        independent = self.bundle("independent", arena=compact, workload="independent", **huginn)
        report, _ = self.run_audit(old, next_depth, independent)
        observed = [cell for cell in report["cells"] if cell["status"] == "ok"]
        self.assertEqual([(c["workload"], c["kv_regime"]) for c in observed], [
            ("historical", dict(layout="rectangular", shared_prompt_kv=False)),
            ("historical", dict(layout="rectangular", shared_prompt_kv=False)),
            ("independent", dict(layout="huginn_role_compact", shared_prompt_kv=False)),
        ])

    def test_rejects_invalid_or_unreported_kv_regime(self):
        for arena, model, workload in (
            (None, "ouro-1.4b", "historical"),
            (dict(layout="rectangular", shared_prompt_kv="false"), "ouro-1.4b", "historical"),
            (dict(layout="huginn_role_compact", shared_prompt_kv=False), "ouro-1.4b", "historical"),
            (dict(layout="rectangular", shared_prompt_kv=True), "huginn-3.5b", "independent"),
        ):
            with self.subTest(arena=arena, model=model, workload=workload), self.assertRaisesRegex(
                ValueError, "A800 KV arena configuration"
            ):
                bundle = self.bundle("invalid", arena=arena, model=model, workload=workload,
                                     draft=8 if model == "huginn-3.5b" else 1, deterministic=True)
                self.run_audit(bundle)

    def test_rejects_tampered_timing_checkpoint(self):
        proof_path, timing_path = self.bundle("partial", complete=False)
        original = read_json(timing_path)

        def rewrite(rows):
            payload = {**original, "pairs": rows}
            del payload["checkpoint_sha256"]
            payload["checkpoint_sha256"] = _payload_digest(payload)
            timing_path.write_text(json.dumps(payload))

        changed = deepcopy(original)
        changed["pairs"][0]["arms"]["ar"]["batch_seconds"] += 1
        timing_path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "Corrupt timing checkpoint"):
            self.run_audit((proof_path, timing_path))

        for rows in (original["pairs"][:-1], original["pairs"][::-1]):
            rewrite(rows)
            with self.assertRaisesRegex(ValueError, "ordered prefix of complete cases"):
                self.run_audit((proof_path, timing_path))

        timing_path.write_text(json.dumps(dict(original, status="ok")))
        with self.assertRaisesRegex(ValueError, "still contains checkpoint metadata"):
            self.run_audit((proof_path, timing_path))

    def test_audits_compressed_timing_and_keeps_the_stored_artifact_hash(self):
        for complete in (False, True):
            proof, plain = self.bundle("artifact", complete=complete)
            compressed = plain.with_suffix(".json.gz")
            wire = gzip.compress(plain.read_bytes(), compresslevel=1, mtime=0)
            compressed.write_bytes(wire)
            raw_report, _ = self.run_audit((proof, plain))
            packed_report, _ = self.run_audit((proof, compressed))
            self.assertEqual(packed_report["counts"], raw_report["counts"])
            raw_cell = next(c for c in raw_report["cells"] if c["status"] != "missing")
            packed_cell = next(c for c in packed_report["cells"] if c["status"] != "missing")
            self.assertEqual(packed_cell.pop("timing"), dict(path=str(compressed), sha256=sha256(wire).hexdigest()))
            raw_cell.pop("timing")
            self.assertEqual(packed_cell, raw_cell)

    def test_strict_prefix_checks_the_predecessor_and_preserves_pair_times(self):
        proof, timing = self.bundle("terminal")
        _, previous = self.bundle("previous", complete=False)
        prefixes = {timing: previous}
        report, _ = self.run_audit((proof, timing), strict_prefixes=prefixes)
        cell = next(row for row in report["cells"] if row["status"] == "ok")
        self.assertEqual(cell["sealed_prefix"], dict(
            path=str(previous), sha256=sha256(previous.read_bytes()).hexdigest(), previous_pairs=3,
            appended_pairs=cell["observed_pairs"] - 3, appended_strict_pairs=cell["strict_pairs"] - 3,
        ))
        old = read_json(previous)
        old["pairs"][0]["arms"]["ar"]["batch_seconds"] += .01
        previous.write_text(json.dumps(old))
        with self.assertRaisesRegex(ValueError, "Corrupt timing checkpoint"):
            self.run_audit((proof, timing), strict_prefixes=prefixes)
        del old["checkpoint_sha256"]
        old["checkpoint_sha256"] = _payload_digest(old)
        previous.write_text(json.dumps(old))
        with self.assertRaisesRegex(ValueError, "not a preserved sealed prefix"):
            self.run_audit((proof, timing), strict_prefixes=prefixes)

    def test_strict_prefix_requires_a_registered_timing_and_distinct_snapshot(self):
        proof, timing = self.bundle("terminal")
        _, wrong = self.bundle("other", draft=2)
        with self.assertRaisesRegex(ValueError, "registered strict timing"):
            self.run_audit((proof, timing), strict_prefixes={wrong: timing})
        with self.assertRaisesRegex(ValueError, "separate snapshot"):
            self.run_audit((proof, timing), strict_prefixes={timing: timing})
        with self.assertRaisesRegex(ValueError, "exact correctness artifact"):
            self.run_audit((proof, timing), strict_prefixes={timing: wrong})

    def test_execution_fingerprint_ignores_only_the_summary_source(self):
        full = self.bundle("full")
        source = read_json(full[0])["setup"]["code_sha256"]
        summary_only = self.bundle("summary-only", workload="independent",
                                   code_sha256=dict(source, **{"a800_summary.py": "0" * 64}))
        both, _ = self.run_audit(full, summary_only)
        self.assertEqual(both["counts"]["ok"], 2)
        changed = self.bundle("changed", workload="independent",
                              code_sha256=dict(source, **{"sglang_compat.py": "7" * 64}))
        with self.assertRaisesRegex(ValueError, "execution source differs"):
            self.run_audit(full, changed)
        missing = self.bundle("missing", workload="independent", code_sha256={})
        with self.assertRaisesRegex(ValueError, "execution source fingerprints"):
            self.run_audit(full, missing)

    def preflight(self, name="ar", *, running=False):
        proof = read_json(self.bundle(name, workload="independent")[0])
        proof["kind"] = "shared_a800_ar_preflight"
        proof["setup"].update(mode="ar_preflight", planned_methods=["wavefront"], methods=[])
        for group in proof["cases"]:
            group["arms"].pop("wavefront")
        arm = proof["cases"][0]["arms"]["ar"]
        arm.update(hf_ar_match=False, strict_match=False)
        arm["requests"][0].update(output_sha256=digest((0, 9, 2)),
                                  first_hf_ar_difference={"index": 1, "actual": 9, "expected": 1})
        proof.update(status="mismatch", passed_cases_by_arm={"ar": 2})
        if running:
            proof.update(status="running", completed_cases=1, cases=proof["cases"][:1])
            del proof["passed_cases_by_arm"]
            proof["checkpoint_sha256"] = _payload_digest(proof)
        path = self.root / f"{name}-preflight.json"
        path.write_text(json.dumps(proof))
        return path

    def test_reports_standalone_ready_cell_and_terminal_ar_mismatch(self):
        good = self.bundle("ready")[0]
        bad = self.preflight()
        report, load = self.run_audit(checks=(good, bad), references={"ouro-1.4b": self.root / "ref.jsonl"})
        self.assertEqual(report["counts"]["ar_mismatch"], 1)
        self.assertEqual(report["counts"]["timing_ready"], 1)
        self.assertEqual(report["counts"]["missing"], 82)
        self.assertEqual([call.kwargs["ar_preflight"] for call in load.call_args_list], [False, True])
        row, = (c for c in report["cells"] if c["status"] == "ar_mismatch")
        self.assertEqual(row["passed_cases_by_arm"], {"ar": 2})
        self.assertEqual(row["hf_differing_requests_by_arm"], {"ar": 1})

    def check_snapshot(self, path, proof, count):
        snapshot = dict(proof, status="running", completed_cases=count, cases=proof["cases"][:count])
        snapshot.pop("passed_cases_by_arm", None)
        snapshot.pop("checkpoint_sha256", None)
        snapshot["checkpoint_sha256"] = _payload_digest(snapshot)
        path.write_text(json.dumps(snapshot))
        return path

    def test_reaudits_a_correctness_prefix_for_live_and_terminal_artifacts(self):
        proof, timing = self.bundle("ready")
        content = read_json(proof)
        old = self.check_snapshot(self.root / "old.json", content, 1)
        current = self.check_snapshot(self.root / "current.json", content, 2)
        report, _ = self.run_audit(checks=(current,), check_prefixes={current: old})
        cell, = (row for row in report["cells"] if row["status"] == "correctness_running")
        self.assertEqual(cell["correctness_prefix"], dict(
            path=str(old), sha256=sha256(old.read_bytes()).hexdigest(), previous_cases=1, appended_cases=1,
        ))
        report, _ = self.run_audit((proof, timing), check_prefixes={proof: current})
        cell, = (row for row in report["cells"] if row["status"] == "ok")
        self.assertEqual(cell["correctness_prefix"]["previous_cases"], 2)
        self.assertEqual(cell["correctness_prefix"]["appended_cases"], len(content["cases"]) - 2)

    def test_rejects_rewritten_resealed_or_unregistered_correctness_prefixes(self):
        proof, timing = self.bundle("ready")
        content = read_json(proof)
        old = self.check_snapshot(self.root / "old.json", content, 1)
        tampered = read_json(old)
        tampered["cases"][0]["arms"]["ar"]["recurrent_forwards"] += 1
        old.write_text(json.dumps(tampered))
        with self.assertRaisesRegex(ValueError, "Corrupt correctness checkpoint"):
            self.run_audit(checks=(proof,), check_prefixes={proof: old})
        self.check_snapshot(old, tampered, 1)
        with self.assertRaisesRegex(ValueError, "not a preserved sealed prefix"):
            self.run_audit((proof, timing), check_prefixes={proof: old})
        tampered["setup"]["gpu_uuid"] = "other-gpu"
        self.check_snapshot(old, tampered, 1)
        with self.assertRaisesRegex(ValueError, "different setup"):
            self.run_audit(checks=(proof,), check_prefixes={proof: old})
        with self.assertRaisesRegex(ValueError, "registered correctness file"):
            self.run_audit(checks=(proof,), check_prefixes={timing: old})
        with self.assertRaisesRegex(ValueError, "separate snapshot"):
            self.run_audit(checks=(proof,), check_prefixes={proof: proof})

    def test_running_checkpoint_cannot_be_relabelled_into_terminal_evidence(self):
        path = self.preflight(running=True)
        report, _ = self.run_audit(checks=(path,))
        self.assertEqual(report["counts"]["ar_running"], 1)
        captured = read_json(path)
        captured["cases"][0]["arms"]["ar"]["hf_ar_match"] = True
        path.write_text(json.dumps(captured))
        with self.assertRaisesRegex(ValueError, "Corrupt correctness checkpoint"):
            self.run_audit(checks=(path,))
        captured["status"] = "mismatch"
        path.write_text(json.dumps(captured))
        with self.assertRaisesRegex(ValueError, "Invalid terminal"):
            self.run_audit(checks=(path,))

    def test_rejects_altered_token_evidence_even_with_unmodified_terminal_status(self):
        path = self.preflight()
        captured = read_json(path)
        captured["cases"][0]["arms"]["ar"]["requests"][0]["first_hf_ar_difference"]["expected"] = 8
        path.write_text(json.dumps(captured))
        with self.assertRaisesRegex(ValueError, "Invalid first token difference"):
            self.run_audit(checks=(path,))
