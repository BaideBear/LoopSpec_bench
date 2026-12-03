from copy import deepcopy
from csv import DictReader
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent.matrix import OURO_DEPTH, sha256_file
from bench.recurrent.packloop_controls import PAPER_CONTROLS, PAPER_WAVEFRONT_TAIL
from scripts.audit_packloop_gsm8k_bands import DEVICE_BYTES, KIND, main, summarize_grid, verify_band, verify_pair
from scripts.audit_shared_a800 import A800
from scripts.freeze_packloop_gsm8k import OUTPUT_TOKENS
from scripts.run_packloop_gsm8k_band import execute, plan_band
from scripts.run_packloop_gsm8k_hf import reference_setup
from scripts.run_packloop_gsm8k_pair import QUEUE_TOKEN_EVIDENCE, TIMING_SCOPES, differences
from scripts.run_shared_a800_cell import run_steps


class PackLoopBandAuditTests(TestCase):
    model = "ouro-2.6b"
    manifest_hash = digest("weights")
    cohort_sha = digest("cohort")
    matrix_sha = digest("matrix")
    manifest = dict(gpu_uuid="GPU-abc", git_commit="123", upstream={"loopspec": "456"}, driver_sha256=digest("band"))

    def test_grid_aggregates_only_audited_ratios_after_all_load_points_are_terminal(self):
        rows = [
            dict(status="ok", speedup_vs_shared_ar=2., speedup_vs_fastest_paper_baseline=.75,
                 queue_token_evidence="verified"),
            dict(status="ok", speedup_vs_shared_ar=4., speedup_vs_fastest_paper_baseline=1.5,
                 queue_token_evidence="fingerprint_only"),
            dict(status="ok", speedup_vs_shared_ar=3., speedup_vs_fastest_paper_baseline=None,
                 queue_token_evidence="verified"),
            dict(status="mismatch", queue_token_evidence="verified"),
            dict(status="kv_capacity_precheck"),
        ]
        for status in ("missing", "planned"):
            report = summarize_grid([*rows, dict(status=status)])
            self.assertEqual(report["pending_load_points"], 1)
            self.assertEqual(report["speedup_vs_fastest_paper_baseline"],
                             dict(audited_load_points=2, median_speedup=None, faster_load_points=None))
        report = summarize_grid(rows)
        self.assertEqual(report["load_points"], 5)
        self.assertEqual(report["accepted_output_evidence"], dict(verified=2, fingerprint_only=1))
        self.assertEqual(report["speedup_vs_shared_ar"],
                         dict(audited_load_points=3, median_speedup=3., faster_load_points=3))
        self.assertEqual(report["speedup_vs_fastest_paper_baseline"],
                         dict(audited_load_points=2, median_speedup=1.125, faster_load_points=1))

    def test_grid_exports_explicit_prechecks_without_rates_or_cuda_errors(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            assets = Path(temp)
            cohort, output, csv = (assets / name for name in ("cohort.json", "audit.json", "status.csv"))
            write_json(cohort, {"fixture": True})
            for name, layers in (("Ouro-1.4B", 24), ("Ouro-2.6B", 48)):
                write_json(assets / "models" / name / "config.json",
                           dict(num_hidden_layers=layers, num_key_value_heads=16, head_dim=128))
            args = ["audit", "--assets", str(assets), "--cohort", str(cohort),
                    "--cohort-sha256", sha256_file(cohort), "--output", str(output), "--csv", str(csv)]
            with patch("sys.argv", args):
                main()
            with csv.open() as stream:
                rows = {(row["model"], row["context"], row["batch"]): row for row in DictReader(stream)}
            failed = rows["ouro-2.6b", "4096", "16"]
            self.assertEqual(failed["status"], "kv_capacity_precheck")
            self.assertEqual(failed["failure_kind"], "kv_capacity_precheck")
            self.assertEqual(failed["stage"], "capacity_precheck")
            self.assertEqual(failed["signal"],
                             f"KV_CAPACITY_PRECHECK: runtime KV {failed['runtime_kv_bytes']} bytes, "
                             f"calibration KV {failed['calibration_kv_bytes']} bytes, "
                             f"device capacity {DEVICE_BYTES} bytes (no CUDA allocation attempted)")
            self.assertEqual(failed["speedup_vs_shared_ar"], "")
            self.assertEqual(failed["speedup_vs_fastest_paper_baseline"], "")
            self.assertEqual(rows["ouro-2.6b", "4096", "8"]["status"], "missing")
            self.assertEqual(rows["ouro-2.6b", "4096", "8"]["signal"], "")

    def setup(self, requests, context=256):
        result = reference_setup(self.model, {"manifest_sha256": self.manifest_hash}, context, 0,
                                 self.cohort_sha, requests)
        del result["sample_set"]
        return dict(result, sample_sets=[0])

    def pair(self, setup, batch):
        def packet(seconds):
            return dict(output_tokens=setup["request_count"] * OUTPUT_TOKENS, output_sha256=digest("outputs"),
                        max_forward_requests=batch, recurrent_forwards=50, mixed_forwards=50 if batch > 1 else 0,
                        backlogged=dict(admitted_at_start=batch, admitted_at_end=setup["request_count"] - 1,
                                        refill_first_tokens=setup["request_count"] - batch - 1, output_tokens=500,
                                        full_forward_observed=True, seconds=seconds, tokens_per_second=500 / seconds))

        return dict(kind="packloop-gsm8k-closed-queue-single-pass-v2", schema_version=1, fixed_a800_matrix=False,
                    references=[], setup=setup, concurrency=batch, timed_pairs_requested=1,
                    reference_role="same_gpu_sglang_ar", correctness={}, timing_scope=TIMING_SCOPES["backlogged"],
                    git_commit=self.manifest["git_commit"], driver_sha256=digest("driver"),
                    paired_end_to_end_speedup=None, paired_backlogged_throughput_ratio=2., status="ok",
                    identity=dict(gpu=A800, gpu_uuid="abc", dtype="torch.bfloat16", model=self.model,
                                  model_manifest_sha256=self.manifest_hash, attention_backend="triton", page_size=1,
                                  deterministic=True, loopspec_commit="456", native_packloop_sha256=digest("adapter")),
                    arena=dict(mapping_rows=batch * OURO_DEPTH * 8,
                               logical_kv_slots=batch * (setup["context"] + OUTPUT_TOKENS)),
                    pairs=[dict(repeat=0, order=["ar", "packloop"], differences=[], strict_match=True,
                                arms={"ar": packet(2.), "packloop": packet(1.)})])

    def requests(self):
        return [SimpleNamespace(request_id=f"gsm8k:{i}", prompt=[i]) for i in range(64)]

    def test_accepts_only_recomputed_full_refill_ratio(self):
        setup = self.setup(self.requests())
        good = self.pair(setup, 2)
        self.assertEqual(verify_pair(good, setup, 2, self.manifest),
                         dict(ar_tokens_per_second=250., packloop_tokens_per_second=500., speedup_vs_shared_ar=2.,
                              queue_token_evidence="fingerprint_only"))
        wrong = deepcopy(good)
        wrong["paired_backlogged_throughput_ratio"] = 9.
        with self.assertRaisesRegex(ValueError, "raw backlogged timings"):
            verify_pair(wrong, setup, 2, self.manifest)
        wrong = deepcopy(good)
        wrong["pairs"][0]["arms"]["ar"]["backlogged"]["admitted_at_end"] = 2
        with self.assertRaisesRegex(ValueError, "full-batch refill"):
            verify_pair(wrong, setup, 2, self.manifest)
        wrong = deepcopy(good)
        wrong["identity"]["gpu_uuid"] = "other"
        with self.assertRaisesRegex(ValueError, "same-GPU"):
            verify_pair(wrong, setup, 2, self.manifest)

    def test_mismatch_has_no_exported_rate_or_speedup(self):
        setup = self.setup(self.requests())
        report = self.pair(setup, 2)
        report["pairs"][0].update(strict_match=False, differences=[{"request_id": "gsm8k:0"}])
        report["pairs"][0]["arms"]["packloop"]["output_sha256"] = digest("different outputs")
        report.update(status="mismatch", paired_backlogged_throughput_ratio=None)
        self.assertEqual(verify_pair(report, setup, 2, self.manifest), {"queue_token_evidence": "fingerprint_only"})

    def test_rebuilds_first_divergence_and_prefix_from_the_original_queue(self):
        requests = self.requests()
        setup = self.setup(requests)
        report = self.pair(setup, 2)
        ar = {request.request_id: [9] * OUTPUT_TOKENS for request in requests}
        rid = requests[1].request_id
        variant = ar[rid].copy()
        variant[12] = 42
        outputs = ar | {rid: variant}
        evidence = dict(schema=QUEUE_TOKEN_EVIDENCE, ar=ar, overrides={"packloop": {rid: variant}})
        report.update(status="mismatch", paired_backlogged_throughput_ratio=None, queue_token_evidence=evidence)
        pair = report["pairs"][0]
        pair.update(strict_match=False, differences=differences(outputs, None, ar))
        pair["arms"]["ar"]["output_sha256"] = digest(ar)
        pair["arms"]["packloop"]["output_sha256"] = digest(outputs)
        worklist = []
        result = verify_pair(report, setup, 2, self.manifest, requests=requests, worklist=worklist)
        self.assertEqual(result, {"queue_token_evidence": "verified"})
        witness, = worklist
        self.assertEqual(witness["request_id"], rid)
        self.assertEqual(witness["first_difference"], dict(index=12, actual=42, expected=9))
        self.assertEqual(witness["prefix_sha256"], digest([*requests[1].prompt, *ar[rid][:12]]))
        self.assertEqual(witness["ar_token_ids"], ar[rid])
        with self.assertRaisesRegex(ValueError, "frozen request order"):
            verify_pair(report, setup, 2, self.manifest, requests=requests[::-1])
        pair["differences"][0]["first_shared_ar_difference"]["index"] = 11
        with self.assertRaisesRegex(ValueError, "first divergence"):
            verify_pair(report, setup, 2, self.manifest, requests=requests)

    def test_paper_ratio_requires_all_controls_and_recomputes_fastest(self):
        setup = self.setup(self.requests())
        report = self.pair(setup, 2)
        arms = {arm: deepcopy(report["pairs"][0]["arms"]["ar"]) for arm in PAPER_CONTROLS}
        arms["block_q4"]["backlogged"].update(seconds=1.25, tokens_per_second=400.)
        report["paper_schedule_controls"] = controls = dict(
            execution_order=["ar", *PAPER_CONTROLS, "packloop"], arms=arms, status="ok",
            differences={arm: [] for arm in PAPER_CONTROLS}, fastest_baseline="block_q4", throughput_ratio=1.25,
        )
        def check():
            return verify_pair(report, setup, 2, self.manifest, paper_baselines=True)

        self.assertEqual(check()["speedup_vs_fastest_paper_baseline"], 1.25)
        self.assertEqual(check()["speedup_vs_shared_ar"], 2.)
        controls["fastest_baseline"] = "ar"
        with self.assertRaisesRegex(ValueError, "best-scheduler"):
            check()
        controls.update(status="mismatch", fastest_baseline=None, throughput_ratio=None)
        arms["block_q4"]["output_sha256"] = digest("wrong")
        controls["differences"]["block_q4"] = [{"request_id": "gsm8k:0"}]
        self.assertIsNone(check()["speedup_vs_fastest_paper_baseline"])
        self.assertEqual(check()["speedup_vs_shared_ar"], 2.)
        del arms["wave"]
        with self.assertRaisesRegex(ValueError, "missing or reordered"):
            check()

    def test_band_verifies_runner_receipts_and_keeps_oom_out_of_ratios(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            assets = Path(temp)
            band, cohort = assets / "band", assets / "cohort.json"
            band.mkdir()
            cohort.write_bytes(b'{"fixture":true}\n')
            self.cohort_sha = sha256_file(cohort)
            write_json(assets / "models/Ouro-2.6B/config.json",
                       dict(num_hidden_layers=48, num_key_value_heads=16, head_dim=128))
            plan = plan_band(assets, cohort, self.cohort_sha, self.model, 256, 2, DEVICE_BYTES, band,
                             memory_fraction=0.92)
            requests = self.requests()
            plan.update(kind=KIND, schema_version=1, gpu_uuid=self.manifest["gpu_uuid"], cohort_sha256=self.cohort_sha,
                        model_inputs_sha256={"0": digest([(r.request_id, r.prompt) for r in requests])})
            manifest = dict(self.manifest, matrix_sha256=self.matrix_sha, inputs={str(cohort): self.cohort_sha})

            def run(path, stage, command):
                if path.name == "b2":
                    (path / "pair.log").write_text("torch.OutOfMemoryError: CUDA out of memory\n")
                    return 1
                data = {"status": "ok"}
                if stage == "pair":
                    data = dict(self.pair(self.setup(requests), 1), narrow_at=4,
                                calibration_sha256=sha256_file(band / "tuning/calibration.json"),
                                width_sweep_sha256=sha256_file(band / "tuning/width.json"))
                    data["arena"]["sglang_memory_fraction"] = 0.92
                write_json(Path(command[-1]), data)
                return 0

            self.assertEqual(execute(plan, band, manifest, run), 1)
            with (patch("scripts.audit_packloop_gsm8k_bands.load_workload",
                        return_value=({"manifest_sha256": self.manifest_hash}, requests)),
                  patch("scripts.audit_packloop_gsm8k_bands.layout_costs", return_value={"packed": SimpleNamespace(
                      require_coverage=lambda *args: None,
                  )}),
                  patch("scripts.audit_packloop_gsm8k_bands.verify_gsm8k_width", return_value=4)):
                rows = verify_band(band, assets, cohort, self.cohort_sha, {}, self.matrix_sha)
                self.assertEqual(rows[0]["speedup_vs_shared_ar"], 2.)
                self.assertEqual(rows[0]["sglang_memory_fraction"], 0.92)
                self.assertEqual((rows[1]["status"], rows[1]["stage"]), ("cuda_oom", "pair"))
                self.assertNotIn("speedup_vs_shared_ar", rows[1])
                (band / "b2/pair.log").write_text("unrelated failure\n")
                with self.assertRaisesRegex(ValueError, "failure evidence changed"):
                    verify_band(band, assets, cohort, self.cohort_sha, {}, self.matrix_sha)

    def test_pair_audit_rejects_the_wrong_memory_regime(self):
        setup = self.setup(self.requests())
        report = self.pair(setup, 2)
        report["arena"]["sglang_memory_fraction"] = 0.90
        with self.assertRaisesRegex(ValueError, "same-GPU BF16"):
            verify_pair(report, setup, 2, self.manifest, memory_fraction=0.92)

    def test_pair_audit_checks_the_wavefront_tail_is_in_the_shared_arena(self):
        setup = self.setup(self.requests())
        report = self.pair(setup, 2)
        with self.assertRaisesRegex(ValueError, "same-GPU BF16"):
            verify_pair(report, setup, 2, self.manifest, wavefront_tail=PAPER_WAVEFRONT_TAIL)
        report["arena"]["logical_kv_slots"] += 2 * PAPER_WAVEFRONT_TAIL
        report["arena"]["wavefront_tail_slots_per_request"] = PAPER_WAVEFRONT_TAIL
        self.assertEqual(verify_pair(report, setup, 2, self.manifest,
                                     wavefront_tail=PAPER_WAVEFRONT_TAIL)["speedup_vs_shared_ar"], 2.)

    def test_warmup_retry_recomputes_one_ratio_and_retains_the_legacy_failure(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            assets = Path(temp)
            band, cohort = assets / "band", assets / "cohort.json"
            band.mkdir()
            write_json(cohort, {"fixture": True})
            self.cohort_sha = sha256_file(cohort)
            write_json(assets / "models/Ouro-2.6B/config.json",
                       dict(num_hidden_layers=48, num_key_value_heads=16, head_dim=128))
            requests = self.requests()
            plan = plan_band(assets, cohort, self.cohort_sha, self.model, 256, 1, DEVICE_BYTES, band,
                             paper_baselines=True)
            manifest = dict(self.manifest, matrix_sha256=self.matrix_sha, inputs={str(cohort): self.cohort_sha})
            plan.update(kind=KIND, schema_version=1, gpu_uuid=self.manifest["gpu_uuid"], cohort_sha256=self.cohort_sha,
                        model_inputs_sha256={"0": digest([(r.request_id, r.prompt) for r in requests])})
            original, retry = band / "b1", assets / "retry"
            retry.mkdir()
            log = original / "pair.log"

            def old_worker(path, stage, command):
                if stage == "pair":
                    log.write_text(
                        '    run(arm, False, requests[:concurrency], "end-to-end")\n'
                        '[rank0]: ValueError: Ouro KV arena exhausted: need 1 slots, have 0\n'
                    )
                    return 1
                write_json(Path(command[-1]), {"status": "ok"})
                return 0

            self.assertEqual(execute(plan, band, manifest, old_worker), 1)
            old_receipt = original / "pipeline.json"
            old = read_json(old_receipt)
            old["failure"] = {"kind": "stage_error"}
            write_json(old_receipt, old)
            band_report = read_json(band / "band.json")
            band_report["cells"][0].update(failure=old["failure"], receipt_sha256=sha256_file(old_receipt))
            write_json(band / "band.json", band_report)

            retry_manifest = dict(old["manifest"], git_commit="fixed")
            report = self.pair(self.setup(requests), 1)
            report.update(git_commit="fixed", narrow_at=4, calibration_sha256=sha256_file(band / "tuning/calibration.json"),
                          width_sweep_sha256=sha256_file(band / "tuning/width.json"))
            report["arena"]["logical_kv_slots"] += PAPER_WAVEFRONT_TAIL
            report["arena"]["wavefront_tail_slots_per_request"] = PAPER_WAVEFRONT_TAIL
            report["paper_schedule_controls"] = dict(
                execution_order=["ar", *PAPER_CONTROLS, "packloop"], status="ok", fastest_baseline="ar",
                throughput_ratio=2., differences={name: [] for name in PAPER_CONTROLS},
                arms={name: report["pairs"][0]["arms"]["ar"] for name in PAPER_CONTROLS},
            )

            def corrected_worker(name, command):
                write_json(Path(command[-1]), report)
                return 0

            self.assertEqual(run_steps(retry, retry_manifest["steps"], retry_manifest, corrected_worker), 0)
            with (patch("scripts.audit_packloop_gsm8k_bands.load_workload",
                        return_value=({"manifest_sha256": self.manifest_hash}, requests)),
                  patch("scripts.audit_packloop_gsm8k_bands.layout_costs", return_value={"packed": SimpleNamespace(
                      require_coverage=lambda *args: None,
                  )}),
                  patch("scripts.audit_packloop_gsm8k_bands.verify_gsm8k_width", return_value=4)):
                def audit(**options):
                    row, = verify_band(band, assets, cohort, self.cohort_sha, {}, self.matrix_sha, **options)
                    return row

                self.assertEqual(audit()["status"], "kv_capacity_rejected")
                recovered = audit(warmup_retries=[(original, retry)])
                self.assertEqual(recovered["speedup_vs_fastest_paper_baseline"], 2.)
                self.assertEqual(recovered["original_warmup_failure"]["receipt_sha256"], sha256_file(old_receipt))
                log.write_text("[rank0]: ValueError: Ouro KV arena exhausted: need 1 slots, have 0\n")
                with self.assertRaisesRegex(ValueError, "untimed warmup"):
                    audit(warmup_retries=[(original, retry)])
                log.write_text(
                    "    outputs[arm], raw[arm] = run(arm, False)\n"
                    "[rank0]: ValueError: Ouro KV arena exhausted: need 1 slots, have 0\n"
                )
                with self.assertRaisesRegex(ValueError, "untimed warmup"):
                    audit(warmup_retries=[(original, retry)])
                timed = audit(timed_retries=[(original, retry)])
                self.assertEqual(timed["speedup_vs_fastest_paper_baseline"], 2.)
                self.assertEqual(timed["original_timed_failure"]["phase"], "timed")
                with self.assertRaisesRegex(ValueError, "one recovery"):
                    audit(warmup_retries=[(original, retry)], timed_retries=[(original, retry)])
                write_json(original / "pair.json", {"status": "ok"})
                with self.assertRaisesRegex(ValueError, "without a completed pair"):
                    audit(timed_retries=[(original, retry)])
