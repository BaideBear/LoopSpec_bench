from collections import Counter
from copy import deepcopy
from itertools import count, product
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import digest, read_json
from bench.recurrent.matrix import CONFIG, OURO_DEPTH, sha256_file
from bench.recurrent.packloop import PackLoopEOQ
from bench.recurrent.packloop_controls import PAPER_CONTROLS, PAPER_WAVEFRONT_TAIL, paper_control_policy
from bench.recurrent.packloop_width import BUDGET, GSM8K_SCHEMA, verify_gsm8k_width
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Lane, Prefill, Readout, Request, Retention, Runtime
from scripts import run_packloop_gsm8k_pair as driver
from scripts.run_packloop_gsm8k_pair import REPEATS, TIMING_SCOPES, BackloggedWindow, paired_queue
from tests.test_recurrent_runtime import OracleExecutor


class PackLoopQueuePairTests(TestCase):
    def setUp(self):
        self.requests = [Request(str(i), (2, i, 3), 6 + i) for i in range(5)]
        self.expected = {
            r.request_id: Runtime(OracleExecutor(), 1, 1).run(
                [r], lambda req: GreedyPipeline(req, OURO_DEPTH),
            ).requests[r.request_id].tokens for r in self.requests
        }

    def test_cli_default_requires_no_hf_and_legacy_repeats_need_opt_in(self):
        opts = ["driver", "--assets", "assets", "--cohort", "cohort", "--cohort-sha256", "digest",
                "--model", "ouro-1.4b", "--context", "256", "--sample-set", "0", "--concurrency", "2",
                "--calibration", "calibration", "--width-sweep", "width",
                "--output", str(Path(__file__).parent / "unused-packloop-result.json")]
        reference = ["--reference", "old", "--reference-sha256", "old-digest"]
        for flags in ([], ["--single-pass"], ["--legacy-repeats", *reference]):
            with (self.subTest(flags=flags), patch.object(sys, "argv", opts + flags),
                  patch.object(driver, "load_workload", side_effect=RuntimeError("stop before loading data")),
                  self.assertRaisesRegex(RuntimeError, "stop before loading data")):
                driver.main()
        with (patch.object(sys, "argv", opts + reference), patch.object(driver, "load_workload") as load,
              self.assertRaises(SystemExit) as error):
            driver.main()
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()

    def run_pair(self, executor, hf, *, fail_spec_run=None, timing_scope="end-to-end", diagnose_drift=False,
                 archived_ar=None, paired64=False, paper_baselines=False):
        clock = count()
        arms = []
        updates = 0

        def make_packloop(audit):
            nonlocal updates
            updates += 1
            arms.append(audit)
            timer = SimpleNamespace(dropped=0, completed=lambda: (0.025,), fails=updates == fail_spec_run)
            releases = Counter()

            def record(admission):
                releases[admission.release] += 1

            policy = PackLoopEOQ(OURO_DEPTH, 1, lambda *_: (0.001, 0.001), narrow_at=3,
                                 device_pass_times=timer.completed, on_admission=record if audit else None)
            policy.release_counts = releases
            return policy, timer

        def wall_clock():
            if diagnose_drift:
                self.fail("Diagnostic must not collect wall-clock timing")
            return next(clock)

        result = paired_queue(executor, self.requests, hf, 2, 64, make_packloop=make_packloop,
                              synchronize=lambda: None, peak_bytes=lambda: 123, reset_peak=lambda: None,
                              clock=wall_clock, timing_scope=timing_scope, diagnose_drift=diagnose_drift,
                              archived_ar=archived_ar, paired64=paired64, paper_baselines=paper_baselines)
        self.assertIsNone(executor.pass_timer)
        self.assertFalse(executor.prompts or executor.nodes)
        return result, arms

    def test_single_pass_has_no_hf_or_audited_runs_and_uses_a_backlogged_queue(self):
        report, arms = self.run_pair(OracleExecutor(), None, timing_scope="backlogged", paired64=True)
        self.assertEqual(report["status"], "ok")
        self.assertIsNotNone(report["paired_backlogged_throughput_ratio"])
        self.assertEqual(report["correctness"], {})
        self.assertEqual(len(arms), 2)  # One warm-up, then one timing execution per arm.
        self.assertFalse(any(arms))
        self.assertEqual([p["repeat"] for p in report["pairs"]], [0])
        self.assertEqual(report["pairs"][0]["order"], ("ar", "packloop"))
        self.assertEqual(report["queue_token_evidence"]["overrides"], {"packloop": {}})
        self.assertEqual(list(report["queue_token_evidence"]["ar"]), [r.request_id for r in self.requests])
        self.assertTrue(all(p["strict_match"] and p["arms"]["packloop"]["backlogged"]["full_forward_observed"]
                            for p in report["pairs"]))

    def test_paper_controls_use_one_measured_queue_and_select_fastest_including_ar(self):
        executor = OracleExecutor()
        report, _ = self.run_pair(executor, None, timing_scope="backlogged", paired64=True, paper_baselines=True)
        controls = report["paper_schedule_controls"]
        self.assertEqual(controls["status"], "ok")
        order = ("ar", *PAPER_CONTROLS, "packloop")
        self.assertEqual(controls["execution_order"], order)
        admitted = [rid for batch in executor.admissions for rid in batch]
        self.assertEqual(admitted, ["0", "1"] * len(order) + [r.request_id for r in self.requests] * len(order))
        arms = report["pairs"][0]["arms"] | controls["arms"]
        rates = {arm: arms[arm]["backlogged"]["tokens_per_second"] for arm in order}
        winner = max(order[:-1], key=rates.get)
        self.assertEqual(controls["fastest_baseline"], winner)
        self.assertAlmostEqual(controls["throughput_ratio"], rates["packloop"] / rates[winner])
        self.assertTrue(all(p["backlogged"]["full_forward_observed"] for p in arms.values()))

    def test_paper_control_mismatch_does_not_supply_a_paper_ratio(self):
        executor = OracleExecutor()
        original = executor.advance

        def inject(batch):
            readouts = original(batch)
            if executor.pass_timer is None:
                for lane in batch:
                    if lane.pack and lane.readout == "target":
                        readouts[lane.key] = Readout((readouts[lane.key].token + 1) % 67)
            return readouts

        with patch.object(executor, "advance", side_effect=inject):
            report, _ = self.run_pair(executor, None, timing_scope="backlogged", paired64=True, paper_baselines=True)
        controls = report["paper_schedule_controls"]
        self.assertEqual(controls["status"], "mismatch")
        self.assertIsNone(controls["fastest_baseline"])
        self.assertIsNone(controls["throughput_ratio"])
        evidence = report["queue_token_evidence"]
        for name in PAPER_CONTROLS:
            self.assertEqual(set(evidence["overrides"][name]), {row["request_id"] for row in controls["differences"][name]})

    def test_paper_round_blocks_separate_draft_and_verification_and_drain_tail(self):
        request = Request("round", (5, 9), 8)
        for arm, width in (("block_q2", 2), ("block_q4", 4)):
            with self.subTest(arm=arm):
                executor = OracleExecutor(lambda prefix, role: OracleExecutor.default_prediction(prefix, "target"))
                result = Runtime(executor, 1, 8).run([request], paper_control_policy(arm, OURO_DEPTH))
                expected = Runtime(OracleExecutor(), 1, 1).run(
                    [request], lambda r: GreedyPipeline(r, OURO_DEPTH),
                )
                self.assertEqual(result.requests[request.request_id].tokens, expected.requests[request.request_id].tokens)
                self.assertEqual([len(batch) for batch in executor.batches if batch[0].loop == OURO_DEPTH - 1],
                                 [width] * (7 // width) + [7 % width])
                self.assertTrue(all(len({lane.loop for lane in batch}) == 1 for batch in executor.batches))
                self.assertTrue(all(lane.pack for batch in executor.batches for lane in batch if lane.loop > 0))

    def test_paper_wavefront_uses_tail_slots_even_with_exact_target_outputs(self):
        request = Request("wave", (3, 5), 128)
        executor = OracleExecutor(lambda prefix, _: OracleExecutor.default_prediction(prefix, "target"))
        result = Runtime(executor, 1, OURO_DEPTH).run([request], paper_control_policy("wave", OURO_DEPTH))
        needed = max(lane.position for tick in executor.batches for lane in tick) + 1
        nominal = len(request.prompt) + request.max_new_tokens
        self.assertEqual(len(result.requests[request.request_id].tokens), request.max_new_tokens)
        self.assertLess(nominal, needed)
        self.assertLessEqual(needed, nominal + PAPER_WAVEFRONT_TAIL)

    def test_five_paired_wall_times_follow_two_audited_runs(self):
        result, arms = self.run_pair(OracleExecutor(), self.expected)
        self.assertEqual((result["status"], result["paired_end_to_end_speedup"]), ("ok", 1.0))
        self.assertEqual(arms, [True, *[False] * REPEATS])
        self.assertEqual([p["repeat"] for p in result["pairs"]], list(range(REPEATS)))
        for i, pair in enumerate(result["pairs"]):
            self.assertTrue(pair["strict_match"])
            self.assertEqual(pair["order"], ("ar", "packloop") if i % 2 == 0 else ("packloop", "ar"))
            self.assertNotIn("queue", pair["arms"]["packloop"])
        for checked in result["correctness"].values():
            self.assertGreater(checked["queue"]["backlogged_decode_forwards_by_requests"][2], 0)

    def test_shared_mismatch_never_constructs_packloop(self):
        wrong = dict(self.expected)
        wrong["0"] = (99, *wrong["0"][1:])
        result, arms = self.run_pair(OracleExecutor(), wrong)
        self.assertEqual(arms, [])
        self.assertEqual(result["status"], "mismatch")
        self.assertIsNone(result["paired_end_to_end_speedup"])
        self.assertEqual(result["pairs"], [])
        self.assertEqual(result["correctness"]["ar"]["differences"][0]["first_hf_ar_difference"]["index"], 0)

    def test_drift_diagnostic_preserves_both_outputs_but_does_not_time(self):
        wrong = dict(self.expected)
        wrong["0"] = (99, *wrong["0"][1:])
        result, arms = self.run_pair(OracleExecutor(), wrong, diagnose_drift=True)
        self.assertEqual(arms, [True])
        self.assertEqual(result["status"], "diagnostic")
        self.assertTrue(result["diagnostic_only"])
        self.assertFalse(result["kernel_attributed"])
        self.assertEqual(result["drift_counts"], dict(strict=4, common_hf_drift=1, method_vs_shared_ar=0))
        self.assertEqual(result["output_token_ids"], dict(ar=self.expected, packloop=self.expected))
        self.assertIsNone(result["timing_scope"])
        self.assertIsNone(result["paired_end_to_end_speedup"])
        self.assertIsNone(result["paired_backlogged_throughput_ratio"])
        self.assertEqual(result["pairs"], [])

    def test_drift_diagnostic_does_not_label_method_disagreement_as_common(self):
        executor = OracleExecutor()

        def predict(prefix, kind):
            output = OracleExecutor.default_prediction(prefix, kind)
            if kind == "target" and prefix[1] == 0 and executor.pass_timer is not None:
                return Readout((output.token + 1) % 67)
            return output

        executor.predict = predict
        result, _ = self.run_pair(executor, self.expected, diagnose_drift=True)
        self.assertEqual(result["drift_counts"], dict(strict=4, common_hf_drift=0, method_vs_shared_ar=1))
        self.assertEqual(result["correctness"]["packloop"]["differences"][0]["request_id"], "0")

    def test_drift_diagnostic_requires_original_occupancy_and_outputs_when_pinned(self):
        result, _ = self.run_pair(OracleExecutor(), self.expected, diagnose_drift=True)
        archive = dict(queue=result["correctness"]["ar"]["queue"],
                       requests=[dict(request_id=rid, output_sha256=digest(output))
                                 for rid, output in self.expected.items()])
        reproduced, _ = self.run_pair(OracleExecutor(), self.expected, diagnose_drift=True, archived_ar=archive)
        self.assertEqual(result, reproduced)
        broken = deepcopy(archive)
        broken["requests"][0]["output_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "archived queue and outputs"):
            self.run_pair(OracleExecutor(), self.expected, diagnose_drift=True, archived_ar=broken)

    def test_timed_packloop_mismatch_withholds_all_speedups(self):
        executor = OracleExecutor()

        def predict(prefix, kind):
            readout = OracleExecutor.default_prediction(prefix, kind)
            if kind == "target" and executor.pass_timer is not None and executor.pass_timer.fails:
                return Readout((readout.token + 1) % 67)
            return readout

        executor.predict = predict
        result, arms = self.run_pair(executor, self.expected, fail_spec_run=3, timing_scope="backlogged")
        self.assertEqual(arms, [True, False, False])
        self.assertIsNone(result["paired_end_to_end_speedup"])
        self.assertIsNone(result["paired_backlogged_throughput_ratio"])
        self.assertEqual([p["strict_match"] for p in result["pairs"]], [True, False])
        packloop = result["pairs"][-1]["arms"]["packloop"]
        self.assertEqual(packloop["differences"][0]["first_shared_ar_difference"]["index"], 0)

    def test_backlogged_pair_uses_measured_token_throughputs(self):
        result, _ = self.run_pair(OracleExecutor(), self.expected, timing_scope="backlogged")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["timing_scope"], TIMING_SCOPES["backlogged"])
        self.assertIsNone(result["paired_end_to_end_speedup"])
        for pair in result["pairs"]:
            windows = {arm: row["backlogged"] for arm, row in pair["arms"].items()}
            self.assertEqual(windows["ar"]["output_tokens"], 26)
            for arm, window in windows.items():
                self.assertEqual((window["admitted_at_start"], window["admitted_at_end"]), (2, 4))
                self.assertEqual(window["refill_first_tokens"], 2)
                self.assertTrue(window["full_forward_observed"])
                self.assertLess(window["output_tokens"], pair["arms"][arm]["output_tokens"])
                self.assertEqual(window["tokens_per_second"], window["output_tokens"] / window["seconds"])
            self.assertEqual(result["paired_backlogged_throughput_ratio"],
                             windows["packloop"]["tokens_per_second"] / windows["ar"]["tokens_per_second"])

    def test_window_counts_refills_and_multi_token_commits_excludes_last_refill(self):
        events = []
        sink = SimpleNamespace(prefill=lambda batch: events.append(("prefill", len(batch))),
                               advance=lambda batch: None, retain=lambda _: None, close=lambda _: None)
        clock = iter((7.0, 9.0)).__next__
        window = BackloggedWindow(sink, self.requests, 2, lambda: events.append("sync"), clock)
        prefills = [Prefill(r, OURO_DEPTH, ()) for r in self.requests]
        window.prefill(prefills[:2])
        window.advance((Lane(("0", 0), None, 3, 4, 0), Lane(("1", 0), None, 3, 5, 0)))
        window.retain(Retention(verified=(("0", 1), ("1", 1))))
        window.prefill(prefills[2:4])
        window.retain(Retention(verified=(("2", 1), ("2", 2), ("3", 1))))
        window.prefill(prefills[4:])
        window.retain(Retention(verified=(("4", 1),)))
        result = window.finish(11)
        self.assertEqual(events, [("prefill", 2), "sync", ("prefill", 2), "sync", ("prefill", 1)])
        self.assertEqual(result, dict(seconds=2.0, output_tokens=7, refill_first_tokens=2,
                                      tokens_per_second=3.5, admitted_at_start=2, admitted_at_end=4,
                                      full_forward_observed=True))
        with self.assertRaisesRegex(ValueError, "account for the complete queue"):
            window.finish(12)

    def test_full_forward_after_final_refill_does_not_qualify_the_window(self):
        sink = SimpleNamespace(prefill=lambda _: {}, advance=lambda _: {}, retain=lambda _: None, close=lambda _: None)
        window = BackloggedWindow(sink, self.requests, 2, lambda: None, iter((1.0, 2.0)).__next__)
        prefills = [Prefill(r, OURO_DEPTH, ()) for r in self.requests]
        window.prefill(prefills[:2])
        window.advance((Lane(("0", 0), None, 3, 4, 0), Lane(("0", 1), None, 4, 5, 0)))
        window.retain(Retention(verified=(("0", 0),)))
        window.prefill(prefills[2:4])
        window.prefill(prefills[4:])
        window.advance((Lane(("3", 0), None, 3, 4, 0), Lane(("4", 0), None, 3, 5, 0)))
        with self.assertRaisesRegex(ValueError, "never advanced all resident requests"):
            window.finish(6)

    def test_backlogged_rejects_a_queue_with_no_intermediate_refill(self):
        with self.assertRaisesRegex(ValueError, "more than two full waves"):
            paired_queue(OracleExecutor(), self.requests[:4], {str(i): self.expected[str(i)] for i in range(4)},
                         2, 64, make_packloop=None, synchronize=None, peak_bytes=None, reset_peak=None,
                         timing_scope="backlogged")

    def test_bf16_cutoff_refuses_other_contexts_engines_and_calibration(self):
        config = read_json(CONFIG)
        identity = dict(model="ouro-1.4b", dtype="torch.bfloat16", deterministic=True,
                        gpu_uuid="gpu-7", native_packloop_sha256="kernel")
        rows = [dict(batch=b, context=4096, repeat=r, shared_ar_match=True, max_forward_requests=b,
                     width_3_seconds=0.75 if b == 4 else 1.25, width_8_seconds=1.0)
                for b, r in product((1, 2, 4), range(3))]
        report = dict(schema=GSM8K_SCHEMA, status="ok", model=identity["model"], identity=identity,
                      contexts=[4096], tokens=BUDGET, matrix_sha256=sha256_file(CONFIG),
                      calibration_sha256="bf16-cal", heldout_start=config["independent_samples_per_dataset"],
                      batches=[1, 2, 4], repeats=3, narrow_at=4, crossover_observed=True, measurements=rows)
        self.assertEqual(verify_gsm8k_width(report, identity, 4, 4096, config, calibration_sha="bf16-cal"), 4)
        for field, value in (("contexts", [1024]), ("identity", dict(identity, dtype="torch.float16")),
                             ("calibration_sha256", "fp16-cal"), ("status", "mismatch")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "matching held-out BF16"):
                verify_gsm8k_width(dict(report, **{field: value}), identity, 4, 4096, config,
                                   calibration_sha="bf16-cal")
        tampered = deepcopy(report)
        tampered["narrow_at"] = 2
        with self.assertRaisesRegex(ValueError, "does not match the held-out"):
            verify_gsm8k_width(tampered, identity, 4, 4096, config, calibration_sha="bf16-cal")
