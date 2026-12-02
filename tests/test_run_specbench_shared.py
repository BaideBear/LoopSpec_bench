from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest, read_json
from bench.recurrent.benchmark import LoopFillHistory
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, SAMPLING_PROTOCOL, PositionSampling, SampleDraw, select_tokens
from scripts import run_specbench_shared as driver
from scripts.run_specbench_hf import KIND, PAPER_THROUGHPUT, collect_conversation, resolve_input_profile, sample_one, verify_reference
from scripts.run_specbench_shared import (
    DRIFT_KIND, FIRST_AR_KIND, SINGLE_PASS_KIND, TRANSCRIPT_FIELDS, FirstSampleAudit, finalize, measure_arm,
    run_ar_preflight, run_pair, run_repeats,
)
from test_recurrent_runtime import OracleExecutor


class ChunkOracle(OracleExecutor):
    def __init__(self):
        super().__init__(self.predict_token)

    @staticmethod
    def predict_token(prefix, kind):
        token = (sum(prefix) + len(prefix)) % 256
        return Readout(token, ((token, 0.9),) if kind == "draft" else ())

    def prefill_chunks(self, chunks):
        return self.prefill(tuple(c.prefill for c in chunks if c.final))


class Turns:
    next_turn = {"specbench:1/0": (None, "specbench:1/1", None)}

    def followup(self, request, result):
        if request.request_id in self.next_turn:
            return Request("specbench:1/1", (*request.prompt, *result.tokens, 40), 5)


class SpecBenchPairTests(TestCase):
    def test_explicit_memory_error_writes_a_terminal_report_without_speedup(self):
        import torch

        with TemporaryDirectory(dir=ROOT) as temp:
            for stage, error, kind in (
                ("setup", torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB."), "cuda_oom"),
                ("setup", ValueError("SGLang KV pool is too small: need 10 slots, have 9"),
                 "kv_capacity_rejected"),
                ("timing", RuntimeError("CUDA error: out of memory"), "cuda_oom"),
                ("setup", torch.OutOfMemoryError("CPU allocation failed"), None),
            ):
                with self.subTest(stage=stage, error=error):
                    output = Path(temp) / f"{stage}-{kind}-{type(error).__name__}.json"
                    opts = ["driver", "--source", "source", "--cohort", "cohort", "--cohort-sha256", "digest",
                            "--model-root", "models", "--model", "ouro-1.4b", "--profile", PAPER_THROUGHPUT,
                            "--batch", "2", "--output", str(output)]

                    def run(args, first_ar_path, progress):
                        if stage == "timing":
                            progress.update(stage=stage, report=dict(kind=SINGLE_PASS_KIND, pairs=[],
                                                                    setup=dict(gpu_uuid="GPU-test")))
                        raise error

                    with (patch.object(sys, "argv", opts), patch.object(driver, "execute", side_effect=run),
                          self.assertRaises(type(error))):
                        driver.main()
                    if kind is None:
                        self.assertFalse(output.exists())
                        continue
                    report = read_json(output)
                    self.assertEqual((report["kind"], report["status"]), (SINGLE_PASS_KIND, "failed"))
                    self.assertIsNone(report["shared_ar_throughput_ratio"])
                    self.assertEqual((report["failure"]["stage"], report["failure"]["kind"]), (stage, kind))
                    self.assertIn(str(error), report["failure"]["signal"])
                    if stage == "timing":
                        self.assertEqual(report["setup"]["gpu_uuid"], "GPU-test")

    def test_paper_cli_defaults_to_single_pass_and_rejects_implicit_legacy(self):
        opts = ["driver", "--source", "source", "--cohort", "cohort", "--cohort-sha256", "digest",
                "--model-root", "models", "--model", "ouro-1.4b", "--profile", PAPER_THROUGHPUT,
                "--batch", "2", "--output", str(Path(__file__).parent / "unused-specbench-result.json")]
        for flags, expected in (([], (True, 1)), (["--single-pass"], (True, 1)),
                                (["--single-pass", "--fixed-cdf"], (True, 1)),
                                (["--legacy-repeats", "--hf-reference", "old",
                                  "--hf-reference-sha256", "old-digest"], (False, 3))):
            with (self.subTest(flags=flags), patch.object(sys, "argv", opts + flags),
                  patch("torch.cuda.device_count", return_value=1),
                  patch.object(driver, "load_inputs", side_effect=RuntimeError("stop before model load")) as load,
                  self.assertRaisesRegex(RuntimeError, "stop before model load")):
                driver.main()
            args, = load.call_args.args
            self.assertEqual((args.paired64, args.repeats), expected)
            self.assertEqual(load.call_args.kwargs["sampling_protocol"],
                             FIXED_CDF_PROTOCOL if "--fixed-cdf" in flags else SAMPLING_PROTOCOL)
        with (patch.object(sys, "argv", opts + ["--repeats", "3"]),
              patch.object(driver, "load_inputs") as load, self.assertRaises(SystemExit) as error):
            driver.main()
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()

    def test_bounded_kv_keeps_concurrency_and_records_load_rejection(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            output = Path(temp) / "bounded.json"
            opts = ["driver", "--source", "source", "--cohort", "cohort", "--cohort-sha256", "digest",
                    "--model-root", "models", "--model", "ouro-1.4b", "--profile", PAPER_THROUGHPUT,
                    "--batch", "8", "--kv-logical-slots", "18000", "--output", str(output)]
            input_setup = dict(model="ouro-1.4b", profile=PAPER_THROUGHPUT, dtype="bfloat16",
                               context=4096, max_new_tokens=1024)
            device = SimpleNamespace(name="test-device", uuid="test-uuid")
            with (patch.object(sys, "argv", opts), patch("torch.cuda.device_count", return_value=1),
                  patch("torch.cuda.get_device_properties", return_value=device),
                  patch.object(driver, "load_inputs", return_value=(Path("model"), None, [object()], input_setup)),
                  patch.object(driver, "load_executor", side_effect=ValueError(
                      "SGLang KV pool is too small: need 72000 slots, have 70000 available",
                  )) as initialize, self.assertRaises(ValueError)):
                driver.main()
            args, _, slots, rows = initialize.call_args.args
            self.assertEqual((args.batch, args.context, args.max_new_tokens), (8, 4096, 1024))
            self.assertEqual((slots, rows), (18000, 136))
            result = read_json(output)
            self.assertEqual(result["setup"]["kv_capacity_mode"], "shared_logical_cap")
            self.assertEqual(result["setup"]["logical_kv_slots"], slots)
            self.assertEqual(result["setup"]["gpu_uuid"], "test-uuid")
            self.assertEqual(result["failure"]["kind"], "kv_capacity_rejected")
            self.assertIsNone(result["shared_ar_throughput_ratio"])

        for invalid in (1, 8 * (4096 + 17)):
            with self.assertRaisesRegex(ValueError, "KV cap"):
                driver.specbench_arena(8, 4096, 16, invalid)

    def test_single_pass_reuses_no_preflight_and_refuses_speedup_on_shared_mismatch(self):
        setup = dict(profile=PAPER_THROUGHPUT, conversations=480, batch=2, context=4096,
                     dtype="bfloat16", temperature=1, max_new_tokens=1024, prefill_chunk_tokens=128,
                     repeats=1)

        def pair_run(runtime, turns, requests, repeat, *, hf_turns, premeasured_ar, archive_outputs,
                     mismatch=False, **kwargs):
            self.assertIsNone(hf_turns)
            self.assertIsNone(premeasured_ar)
            self.assertTrue(archive_outputs)
            return dict(repeat=repeat, order=("ar", "loopfill") if repeat % 2 == 0 else ("loopfill", "ar"),
                        arms={"ar": {"seconds": 4}, "loopfill": {"seconds": 2}}, shared_ar_match=not mismatch,
                        complete_corpus=True, full_concurrency_observed=True, independent_hf_match=None,
                        output_token_ids={"ar": {"row": [1]}, "loopfill": {"row": [2 if mismatch else 1]}},
                        differences={"row": {}} if mismatch else {})

        for mismatch in (False, True):
            with (self.subTest(mismatch=mismatch),
                  patch("scripts.run_specbench_shared.measure_arm", side_effect=AssertionError("unexpected preflight")),
                  patch("scripts.run_specbench_shared.print", create=True),
                  patch("scripts.run_specbench_shared.run_pair",
                        side_effect=lambda *args, **kwargs: pair_run(*args, mismatch=mismatch, **kwargs))):
                report = dict(kind=SINGLE_PASS_KIND, setup=setup, pairs=[], shared_ar_throughput_ratio=None)
                run_repeats(report, None, None, range(480), None, paper_full=True, save=lambda _: None)
                self.assertEqual(len(report["pairs"]), 1)
                self.assertEqual(report["status"], "mismatch" if mismatch else "ok")
                self.assertEqual(report["shared_ar_throughput_ratio"], None if mismatch else 2)
                self.assertEqual("output_token_ids" in report["pairs"][0], mismatch)
                self.assertEqual(report["pairs"][0].get("shared_output_token_ids"), None if mismatch else {"row": [1]})

    def test_preserves_untimed_ar_transcript_if_first_loopfill_arm_fails(self):
        runtime = Runtime(ChunkOracle(), 2, 8)
        turns = Turns()
        requests = [Request("specbench:1/0", (2, 3), 5), Request("specbench:2/0", (20, 11), 8)]
        common = dict(depth=4, loopfill=dict(nodes=3, indexed=True), history_mode="online",
                      synchronize=lambda: None)
        packet, tokens = measure_arm(runtime, turns, requests, "ar", **common)
        hf = {rid: dict(row, token_ids=tokens[rid]) for rid, row in packet["turns"].items()}
        report = dict(kind=DRIFT_KIND, status="running", pairs=[], diagnostic_only=True,
                      independent_reference_sha256="ref", setup=dict(profile=PAPER_THROUGHPUT, repeats=1, batch=2))
        paired, unpaired = [], []

        def fail_on_loopfill(*args, **kwargs):
            if args[-1] == "ar":
                self.assertFalse(unpaired)
                return packet, tokens
            self.assertEqual(len(unpaired), 1)
            raise RuntimeError("LoopFill interrupted")

        with patch("scripts.run_specbench_shared.FULL_COUNTS", (2, 3)), \
                patch("scripts.run_specbench_shared.measure_arm", side_effect=fail_on_loopfill):
            with self.assertRaisesRegex(RuntimeError, "LoopFill interrupted"):
                run_repeats(report, runtime, turns, requests, hf, paper_full=True, save=paired.append,
                            save_first_ar=lambda row: unpaired.append(deepcopy(row)), **common)
            with self.assertRaisesRegex(ValueError, "only"):
                run_repeats(dict(report, kind="specbench_shared_continuous_pair"), runtime, turns, requests, hf,
                            paper_full=True, save=paired.append, save_first_ar=unpaired.append, **common)
        self.assertEqual((report["status"], report["pairs"], paired), ("running", [], []))
        [receipt] = unpaired
        self.assertEqual((receipt["kind"], receipt["status"], receipt["independent_reference_sha256"]),
                         (FIRST_AR_KIND, "unpaired", "ref"))
        self.assertEqual(receipt["output_token_ids"], tokens)
        self.assertTrue(all(set(row) == set(TRANSCRIPT_FIELDS) for row in receipt["turns"].values()))
        self.assertNotIn("seconds", receipt["layout"])
        with self.assertRaisesRegex(ValueError, "cannot publish"):
            finalize(receipt)

    def test_full_paper_replay_qualifies_first_ar_and_never_publishes_a_subset(self):
        runtime = Runtime(ChunkOracle(), 2, 8)
        turns = Turns()
        requests = [Request("specbench:1/0", (2, 3), 5), Request("specbench:2/0", (20, 11), 8)]
        common = dict(depth=4, loopfill=dict(nodes=3, indexed=True), history_mode="online",
                      synchronize=lambda: None)
        packet, tokens = measure_arm(runtime, turns, requests, "ar", **common)
        hf = {rid: dict(row, token_ids=tokens[rid]) for rid, row in packet["turns"].items()}

        def run(*, reject_first=False, reject_second=False, insufficient_batch=False, collect_drift=False):
            reference = deepcopy(hf)
            if reject_first:
                reference["specbench:1/0"]["token_ids"] = (-1,)
            arms, saved = [], []

            def measure(*args, **kwargs):
                arm = args[-1]
                arms.append(arm)
                measured, generated = measure_arm(*args, **kwargs)
                if reject_second and arms == ["ar", "loopfill", "loopfill"]:
                    measured["turns"]["specbench:1/0"]["stop"] = "unexpected"
                if insufficient_batch:
                    measured["max_forward_requests"] = 1
                return measured, generated

            report = dict(
                kind="specbench_shared_continuous_pair", status="running", pairs=[],
                independent_reference_sha256="reference",
                setup=dict(profile=PAPER_THROUGHPUT, conversations=2, batch=2, context=4096,
                           dtype="bfloat16", temperature=1, max_new_tokens=1024,
                           prefill_chunk_tokens=128, repeats=3, warmup=1),
            )
            if collect_drift:
                report.update(kind=DRIFT_KIND, diagnostic_only=True)
            with patch("scripts.run_specbench_shared.FULL_COUNTS", (2, 3)), \
                    patch("scripts.run_specbench_shared.measure_arm", side_effect=measure):
                result = run_repeats(report, runtime, turns, requests, reference, paper_full=True,
                                     save=lambda snapshot: saved.append(deepcopy(snapshot)), **common)
            return result, arms, saved

        for failure, status in (("reject_first", "mismatch"), ("insufficient_batch", "insufficient_batch")):
            with self.subTest(failure=failure):
                report, arms, saved = run(**{failure: True})
                self.assertEqual(arms, ["ar"])
                self.assertEqual(report["status"], status)
                self.assertEqual(report["rejected_stage"], "before_first_timed_loopfill_arm")
                self.assertEqual(report["setup"]["warmup"], 1)
                self.assertEqual(report["setup"]["requested_repeats"], 3)
                self.assertNotIn("pairs", report)
                self.assertNotIn("seconds", report["layout"])
                self.assertEqual(saved, [report])

        report, arms, saved = run(reject_second=True)
        self.assertEqual(arms, ["ar", "loopfill", "loopfill", "ar"])
        self.assertEqual((report["status"], report["first_rejected_repeat"]), ("mismatch", 1))
        self.assertTrue(report["pairs"][0]["shared_ar_match"])
        self.assertEqual(len(report["pairs"]), 2)
        self.assertTrue(all(p["shared_ar_throughput_ratio"] is None for s in saved for p in s["pairs"]))

        report, arms, saved = run()
        self.assertEqual(arms, ["ar", "loopfill", "loopfill", "ar", "ar", "loopfill"])
        self.assertEqual(report["status"], "ok")
        self.assertTrue(all(p["shared_ar_throughput_ratio"] for p in report["pairs"]))
        self.assertTrue(all("output_token_ids" not in p for p in report["pairs"]))
        self.assertTrue(all(p["shared_ar_throughput_ratio"] is None for s in saved[:-1] for p in s["pairs"]))

        report, arms, saved = run(collect_drift=True, reject_first=True)
        self.assertEqual(arms, ["ar", "loopfill", "loopfill", "ar", "ar", "loopfill"])
        self.assertEqual(report["status"], "collected")
        self.assertFalse(report["independent_reference_verified"])
        self.assertEqual([s["status"] for s in saved], ["running", "running", "collected"])
        self.assertTrue(all(p["shared_ar_match"] and p["independent_hf_match"] is False
                            and p["shared_ar_throughput_ratio"] is None for p in report["pairs"]))
        self.assertTrue(all(p["output_token_ids"]["ar"] == p["output_token_ids"]["loopfill"]
                            for p in report["pairs"]))
        with self.assertRaisesRegex(ValueError, "cannot publish"):
            finalize(report)

        report, arms, _ = run(collect_drift=True, reject_second=True, reject_first=True)
        self.assertEqual(arms, ["ar", "loopfill", "loopfill", "ar"])
        self.assertEqual((report["status"], report["first_rejected_repeat"]), ("method_disagreement", 1))
        self.assertEqual(len(report["pairs"]), 2)
        self.assertIsNone(report["pairs"][1]["shared_ar_throughput_ratio"])

        report, arms, _ = run(collect_drift=True, insufficient_batch=True, reject_first=True)
        self.assertEqual(arms, ["ar"])
        self.assertEqual(report["status"], "insufficient_batch")
        self.assertFalse(report["pairs"])

    def test_ar_preflight_runs_only_ar_and_never_returns_timing(self):
        runtime = Runtime(ChunkOracle(), 2, 8)
        turns = Turns()
        requests = [Request("specbench:1/0", (2, 3), 5), Request("specbench:2/0", (20, 11), 8)]
        common = dict(depth=4, loopfill=dict(nodes=3, indexed=True), history_mode="online",
                      synchronize=lambda: None)
        packet, tokens = measure_arm(runtime, turns, requests, "ar", **common)
        hf = {rid: dict(row, token_ids=tokens[rid]) for rid, row in packet["turns"].items()}
        with patch("scripts.run_specbench_shared.measure_arm", wraps=measure_arm) as measure:
            result = run_ar_preflight(runtime, turns, requests, hf, **common)
            self.assertEqual(measure.call_count, 1)
            self.assertEqual(measure.call_args.args[-1], "ar")
        self.assertEqual((result["status"], result["hf_exact_turns"]), ("ok", 3))
        self.assertTrue(result["full_concurrency_observed"])
        self.assertFalse(result["complete_corpus"])
        self.assertIsNone(result["first_sample_disagreements"])
        self.assertNotIn("seconds", result["layout"])
        self.assertNotIn("pairs", result)

        hf["specbench:1/1"]["prompt_sha256"] = "different-prompt"
        changed = run_ar_preflight(runtime, turns, requests, hf, **common)
        self.assertEqual((changed["status"], changed["hf_exact_turns"]), ("mismatch", 2))
        diff = changed["hf_differences"]["specbench:1/1"]
        self.assertTrue(diff["input_differs"])
        self.assertIsNone(diff["first_token_difference"])
        with self.assertRaisesRegex(ValueError, "turn coverage differs"):
            run_ar_preflight(runtime, turns, requests, {}, **common)

    def test_sample_trace_includes_only_first_difference_under_same_prefix(self):
        import torch

        reference = {
            "turn0": dict(prompt_sha256=digest((7, 9)), token_ids=(0, 2, 0)),
            "turn1": dict(prompt_sha256=digest((7, 9, 8)), token_ids=(2,)),
        }
        audit = FirstSampleAudit(reference)
        logits = torch.tensor([[3., 4., 1.], [1., 4., 0.]])
        audit.write((4, 1), (7, 9))
        intervals = {}
        select_tokens(logits, [SampleDraw(1, 0), None], intervals=intervals)
        audit.record(("turn0",), ((4, 1),), logits[:1], samples=[intervals[0]])
        self.assertFalse(audit.differences)
        audit.write((6, 8), (0, 10))
        intervals = {}
        select_tokens(logits, [SampleDraw(1, 0.5)] * 2, intervals=intervals)
        audit.record(("turn0", "turn1"), ((4, 1, 6), (4, 1, 8)), logits,
                     samples=[intervals[i] for i in range(2)])
        evidence = audit.differences["turn0"]
        self.assertEqual((evidence["index"], evidence["hf_token"], evidence["hf_token_logit"]), (1, 2, 1.))
        self.assertEqual(evidence["prefix_sha256"], digest((7, 9, 0)))
        self.assertEqual(evidence["sample"], intervals[0])
        self.assertEqual(evidence["sample"]["token"], 1)
        self.assertLessEqual(evidence["sample"]["lower_mass"], evidence["sample"]["target_mass"])
        self.assertLess(evidence["sample"]["target_mass"], evidence["sample"]["upper_mass"])
        self.assertNotIn("turn1", audit.differences)
        audit.verify({"turn0": dict(first_token_difference=dict(index=1, actual=1, expected=2)),
                      "turn1": dict(first_token_difference=None)})
        with self.assertRaisesRegex(ValueError, "does not cover"):
            audit.verify({})

    def test_common_runtime_records_all_turns_and_actual_batching(self):
        runtime = Runtime(ChunkOracle(), 2, 8)
        turns = Turns()
        requests = [Request("specbench:1/0", (2, 3), 5), Request("specbench:2/0", (20, 11), 8)]
        pair = run_pair(runtime, turns, requests, 1, depth=4, loopfill=dict(nodes=3, indexed=True),
                        history_mode="online", synchronize=lambda: None)
        self.assertEqual(pair["order"], ("loopfill", "ar"))
        self.assertTrue(pair["shared_ar_match"] and pair["full_concurrency_observed"])
        self.assertFalse(pair["complete_corpus"])
        self.assertEqual(set(pair["arms"]["ar"]["turns"]), {"specbench:1/0", "specbench:1/1", "specbench:2/0"})
        self.assertEqual(pair["arms"]["loopfill"]["final_history"]["sequences"], 3)
        self.assertIsNone(finalize({"setup": {"repeats": 1}, "pairs": [pair]})["pairs"][0]["shared_ar_throughput_ratio"])

    def test_online_history_starts_empty_after_warmup_and_between_repeats(self):
        runtime = Runtime(ChunkOracle(), 2, 8)
        turns = Turns()
        requests = [Request("specbench:1/0", (2, 3), 5), Request("specbench:2/0", (20, 11), 8)]
        options = dict(depth=4, loopfill=dict(nodes=3, indexed=True),
                       history_mode="online", synchronize=lambda: None)
        histories = []

        def fresh(*args, **kwargs):
            history = LoopFillHistory(*args, **kwargs)
            self.assertEqual(history.fingerprint(), dict(sequences=0, sha256=digest([])))
            histories.append(history)
            return history

        with patch("scripts.run_specbench_shared.LoopFillHistory", side_effect=fresh):
            warmup, _ = measure_arm(runtime, turns, requests[:1], "loopfill", **options)
            first, second = [run_pair(runtime, turns, requests, repeat, archive_outputs=True, **options)
                             for repeat in (0, 1)]
        self.assertEqual(len({id(history.lookup) for history in histories}), 3)
        self.assertEqual(warmup["final_history"]["sequences"], 2)
        for pair in (first, second):
            self.assertIsNone(pair["arms"]["ar"]["final_history"])
            arm = pair["arms"]["loopfill"]
            expected = [digest(pair["output_token_ids"]["loopfill"][rid]) for rid in arm["turns"]]
            self.assertEqual(arm["final_history"], dict(sequences=3, sha256=digest(expected)))

    def test_changed_answer_records_divergent_followup_prompt(self):
        def measured(runtime, turns, requests, arm, **kwargs):
            first = "specbench:1/0"
            second = "specbench:1/1"
            packets = {first: dict(prompt_sha256="same", stop="length"),
                       second: dict(prompt_sha256=f"{arm}-specific", stop="length")}
            return (dict(turns=packets, max_forward_requests=2, mixed_forwards=1, max_prefill_tokens=128),
                    {first: (1,) if arm == "ar" else (2,), second: (5,)})

        requests = [Request("specbench:1/0", (3,), 5), Request("specbench:2/0", (20,), 8)]
        with patch("scripts.run_specbench_shared.measure_arm", side_effect=measured):
            pair = run_pair(Runtime(ChunkOracle(), 2, 8), Turns(), requests, 0, depth=4, loopfill={},
                            history_mode="local-only", synchronize=lambda: None)
        self.assertEqual(pair["differences"]["specbench:1/0"]["first_token_difference"],
                         {"index": 0, "actual": 2, "expected": 1})
        self.assertTrue(pair["differences"]["specbench:1/1"]["input_differs"])
        self.assertIsNone(pair["shared_ar_throughput_ratio"])

    def test_ratio_requires_all_repeats_and_real_full_corpus_batches(self):
        pair = dict(arms={"ar": {"seconds": 4}, "loopfill": {"seconds": 2}}, shared_ar_match=True,
                    complete_corpus=True, full_concurrency_observed=True, shared_ar_throughput_ratio=None)
        report = dict(setup={"repeats": 2}, pairs=[pair, deepcopy(pair)])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            finalize(dict(report, pairs=[pair]))
        self.assertEqual(finalize(deepcopy(report))["pairs"][0]["shared_ar_throughput_ratio"], 2)
        for key in ("shared_ar_match", "complete_corpus", "full_concurrency_observed"):
            altered = deepcopy(report)
            altered["pairs"][1][key] = False
            self.assertTrue(all(p["shared_ar_throughput_ratio"] is None for p in finalize(altered)["pairs"]))

        report["independent_reference_sha256"] = "external-reference"
        report["pairs"][0]["independent_hf_match"] = True
        report["pairs"][1]["independent_hf_match"] = False
        result = finalize(report)
        self.assertEqual(result["status"], "mismatch")
        self.assertFalse(result["independent_reference_verified"])
        self.assertTrue(all(p["shared_ar_throughput_ratio"] is None for p in result["pairs"]))

    def test_paper_workload_enforces_generation_settings_and_independent_gate(self):
        def args(**change):
            return SimpleNamespace(**(dict(profile=PAPER_THROUGHPUT, context=None,
                                           max_new_tokens=None, temperature=1, dtype="bfloat16") | change))

        paper = args()
        resolve_input_profile(paper)
        self.assertEqual((paper.context, paper.max_new_tokens), (4096, 1024))
        engineering = args(profile="engineering")
        resolve_input_profile(engineering)
        self.assertEqual((engineering.context, engineering.max_new_tokens), (2048, 128))
        for field, value in (("context", 2048), ("max_new_tokens", 128), ("temperature", 0), ("dtype", "float16")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "paper throughput"):
                resolve_input_profile(args(**{field: value}))
        setup = dict(vars(paper), conversations=480, batch=16, prefill_chunk_tokens=128, repeats=1)
        pair = dict(arms={"ar": {"seconds": 4}, "loopfill": {"seconds": 2}}, shared_ar_match=True,
                    complete_corpus=True, full_concurrency_observed=True, independent_hf_match=True)
        report = dict(setup=setup, pairs=[pair])
        self.assertIsNone(finalize(deepcopy(report))["pairs"][0]["shared_ar_throughput_ratio"])
        report["independent_reference_sha256"] = "reference"
        self.assertEqual(finalize(deepcopy(report))["pairs"][0]["shared_ar_throughput_ratio"], 2)
        report["setup"]["max_new_tokens"] = 128
        self.assertIsNone(finalize(deepcopy(report))["pairs"][0]["shared_ar_throughput_ratio"])

    def test_independent_mismatch_is_separate_from_shared_ar_match(self):
        runtime = Runtime(ChunkOracle(), 2, 8)
        turns = Turns()
        first = Request("specbench:1/0", (2, 3), 5)
        second = Request("specbench:2/0", (20, 11), 8)
        common = dict(depth=4, loopfill=dict(nodes=3, indexed=True), history_mode="online",
                      synchronize=lambda: None)
        runs = run_pair(runtime, turns, [first, second], 0, **common)["arms"]["ar"]["turns"]
        hf = {rid: dict(row, token_ids=(99,) * row["output_tokens"]) for rid, row in runs.items()}
        hf["specbench:1/1"]["prompt_sha256"] = "different-prompt"
        pair = run_pair(runtime, turns, [first, second], 1, hf_turns=hf, **common)
        self.assertTrue(pair["shared_ar_match"])
        self.assertFalse(pair["independent_hf_match"])
        for arm in ("ar", "loopfill"):
            self.assertEqual(pair["hf_differences"][arm]["specbench:1/0"]["first_token_difference"]["index"], 0)
            followup = pair["hf_differences"][arm]["specbench:1/1"]
            self.assertTrue(followup["input_differs"])
            self.assertIsNone(followup["first_token_difference"])

    def test_reference_validates_followups_and_eos(self):
        class Reference:
            def generate(self, prompt, *, budget, choose_token, eos_ids):
                return {"token_ids": [[7] if 7 in eos_ids else [6] * budget]}

        requests = [Request("specbench:1/0", (2, 3), 5, frozenset({7}),
                            sampling=PositionSampling(1, 123, "specbench:1/0"))]
        turns = Turns()
        rows = collect_conversation(Reference(), turns, requests[0])
        self.assertEqual(rows["specbench:1/0"]["stop"], "eos")
        self.assertEqual(rows["specbench:1/1"]["prompt_sha256"], digest((2, 3, 7, 40)))
        self.assertEqual(rows["specbench:1/1"]["stop"], "length")
        setup = {"conversations": 1}
        report = dict(schema_version=1, kind=KIND, status="ok", setup=setup, turns=rows,
                      turns_sha256=digest(rows), execution={"batch": 1, "attention": "hf_checkpoint_eager"})
        self.assertEqual(verify_reference(report, setup, turns, requests), rows)
        rows["specbench:1/1"]["prompt_sha256"] = rows["specbench:1/0"]["prompt_sha256"]
        report["turns_sha256"] = digest(rows)
        with self.assertRaisesRegex(ValueError, "turn evidence differs"):
            verify_reference(report, setup, turns, requests)

    def test_hf_inverse_cdf_replays_shared_draws_with_same_logits(self):
        import torch

        draws = [SampleDraw(1, 0), SampleDraw(1, 0.25), SampleDraw(1, 0.5), SampleDraw(1, 1 - 2**-24)]
        for dtype in (torch.float16, torch.bfloat16):
            logits = torch.tensor([[float("-inf"), 0, float("-inf"), 0, 0, 0]], dtype=dtype)
            for draw in draws:
                self.assertEqual(int(sample_one(logits, draw)), int(select_tokens(logits, [draw])))
