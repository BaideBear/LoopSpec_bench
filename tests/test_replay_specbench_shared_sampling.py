from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import importlib.util

from bench.common import digest
from bench.recurrent.runtime import Request, RequestResult
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, SAMPLING_PROTOCOL, PositionSampling, select_tokens
from scripts.replay_specbench_shared_sampling import capture, capture_method, select_examples


@skipUnless(importlib.util.find_spec("torch"), "requires tensor sampler")
class SharedSamplingReplayTests(TestCase):
    def setUp(self):
        self.a, self.b = [
            Request(rid, prompt, 10, sampling=PositionSampling(1.0, 42, rid))
            for rid, prompt in (("a", (10,)), ("b", (20,)))
        ]
        self.reference = {r.request_id: dict(token_ids=(1, 1), prompt_sha256=digest(r.prompt))
                          for r in (self.a, self.b)}
        self.examples = [(r, (1, 1), 2, digest((*r.prompt, 1)), None) for r in (self.a, self.b)]
        self.runtime = SimpleNamespace(executor=SimpleNamespace(audit=None))
        self.setup = dict(batch=2, target_depth=4, history="online", loopfill={}, warmup=1)

    def dispatch(self, *, reproduce=True, batched=True):
        import torch

        calls = []

        def measure(runtime, turns, requests, arm, **kwargs):
            calls.append((arm, [r.request_id for r in requests]))
            if runtime.executor.audit is None:
                return
            audit = runtime.executor.audit
            for index, logits in enumerate(((-100, 100, -100), (-100, -100, 100))):
                if index == 1 and not reproduce:
                    logits = (-100, 100, -100)
                for group in ((self.a, self.b),) if batched else ((self.a,), (self.b,)):
                    ids = [r.request_id for r in group]
                    paths = [(10 if r is self.a else 20,) + ((99,) if index else ()) for r in group]
                    for r, path in zip(group, paths, strict=True):
                        audit.write(path, (*r.prompt, 1)[:len(path)])
                    scores = torch.tensor([logits] * len(group), dtype=torch.float32)
                    intervals = {}
                    select_tokens(scores, [r.sampling.draw(index) for r in group], intervals=intervals)
                    audit.record(ids, paths, scores, samples=[intervals[i] for i in range(len(group))])
            self.fail("The audit must stop as soon as all selected disagreements are replayed")

        return calls, measure

    def test_warmup_then_capture_original_queue_and_draw(self):
        calls, measure = self.dispatch()
        with patch("scripts.run_specbench_shared.measure_arm", side_effect=measure):
            traces = capture(self.runtime, None, [self.a, self.b], self.reference, self.examples,
                             setup=self.setup, synchronize=lambda: None)
        self.assertIsNone(self.runtime.executor.audit)
        self.assertEqual(calls, [("ar", ["a"]), ("loopfill", ["a"]), ("ar", ["a", "b"])])
        self.assertEqual({name: row["independent_sampler_on_shared_logits"] for name, row in traces.items()},
                         {"a": 2, "b": 2})
        self.assertEqual(traces["a"]["readout_requests"], ["a", "b"])
        self.assertEqual(traces["a"]["prefix_sha256"], digest((10, 1)))

    def test_rejects_changed_selection_or_missing_real_batch_and_cleans_up(self):
        for options, error in ((dict(reproduce=False), "no longer reproduces"),
                               (dict(batched=False), "full-batch")):
            with self.subTest(options=options):
                _, measure = self.dispatch(**options)
                with patch("scripts.run_specbench_shared.measure_arm", side_effect=measure), \
                        self.assertRaisesRegex(ValueError, error):
                    capture(self.runtime, None, [self.a, self.b], self.reference, self.examples,
                            setup=self.setup, synchronize=lambda: None)
                self.assertIsNone(self.runtime.executor.audit)

    def test_only_selects_distinct_first_batch_witnesses(self):
        report = dict(kind="specbench_shared_ar_preflight", complete_corpus=True,
                      rejected_stage="before_first_timed_loopfill_arm", setup=dict(batch=1))
        with patch("scripts.replay_specbench_shared_sampling.replay_cases", return_value=self.examples):
            self.assertEqual(select_examples(report, {}, "ref", None, [self.a, self.b], ["a"]),
                             self.examples[:1])
            for ids in (["b"], ["a", "a"]):
                with self.assertRaisesRegex(ValueError, "initial request batch"):
                    select_examples(report, {}, "ref", None, [self.a, self.b], ids)

    def test_later_targets_keep_the_original_queue_and_reject_unverified_turns(self):
        later = Request("later", (30,), 10, sampling=PositionSampling(1.0, 42, "later"))
        report = dict(kind="specbench_shared_ar_preflight", complete_corpus=True,
                      rejected_stage="before_first_timed_loopfill_arm", setup=self.setup)
        initial = [self.a, later, self.b]
        with patch("scripts.replay_specbench_shared_sampling.replay_cases", return_value=self.examples):
            selected = select_examples(report, {}, "ref", None, initial, ["b"], allow_later_turns=True)
            self.assertEqual(selected, self.examples[1:])
            with self.assertRaisesRegex(ValueError, "original queue"):
                select_examples(report, {}, "ref", None, initial, ["b", "changed-input/1"], allow_later_turns=True)
        calls, measure = self.dispatch()
        with patch("scripts.run_specbench_shared.measure_arm", side_effect=measure):
            traces = capture(self.runtime, None, initial, self.reference, selected, setup=self.setup,
                             synchronize=lambda: None)
        self.assertEqual(calls[-1], ("ar", ["a", "later", "b"]))
        self.assertEqual(list(traces), ["b"])
        self.assertEqual(traces["b"]["prefix_sha256"], digest((20, 1)))

    def test_captures_both_method_arms_on_the_archived_path_and_draw(self):
        import torch

        rid = self.a.request_id
        draw = self.a.sampling.draw(1)
        witness = dict(index=1, prefix_tokens=2, prefix_sha256=digest((10, 1)), actual=2, expected=1,
                       sample_draw=dict(temperature=draw.temperature, uniform=draw.uniform))
        outputs = {"ar": {"a": [1, 1], "b": [0]}, "loopfill": {"a": [1, 2], "b": [0]}}
        packet = dict(turns={"a": {"prompt_sha256": digest((10,))}, "b": {"prompt_sha256": digest((20,))}},
                      final_history=None, max_forward_requests=2, mixed_forwards=1, max_prefill_tokens=2)
        arms = {"ar": packet, "loopfill": dict(packet, final_history={"sequences": 2})}
        pair = dict(arms=arms, order=["ar", "loopfill"], output_token_ids=outputs)
        calls = []

        def measure(runtime, turns, requests, arm, **kwargs):
            calls.append(arm)
            audit = runtime.executor.audit
            if audit is None:
                return
            audit.write([10, 11, 12], [10, 1, 0])
            token = outputs[arm][rid][1]
            scores = torch.tensor([[-100., 100. if token == 1 else -100., 100. if token == 2 else -100.]])
            intervals = {}
            select_tokens(scores, [draw], intervals=intervals)
            audit.record([rid], [(10, 12)], scores, samples=[None])  # Ignore a different branch.
            audit.record([rid], [(10, 11)], scores, samples=[intervals[0]])
            return arms[arm], outputs[arm]

        with patch("scripts.run_specbench_shared.measure_arm", side_effect=measure):
            traces = capture_method(self.runtime, None, [self.a, self.b], pair, {rid: witness}, setup=self.setup,
                                    synchronize=lambda: None)
        self.assertEqual(calls, ["ar", "loopfill", "ar", "loopfill"])
        self.assertIsNone(self.runtime.executor.audit)
        self.assertTrue(all(traces[rid][arm]["emitted_with_expected_draw"] for arm in arms))
        ar, loopfill = [traces[rid][arm]["target_readouts"] for arm in arms]
        self.assertEqual(([r["independent_sampler_token"] for r in ar],
                          [r["independent_sampler_token"] for r in loopfill]), ([1], [2]))
        self.assertNotEqual(ar[0]["logits_sha256"], loopfill[0]["logits_sha256"])
        changed = dict(pair, output_token_ids={"ar": outputs["ar"], "loopfill": {"a": [1, 0], "b": [0]}})
        with patch("scripts.run_specbench_shared.measure_arm", side_effect=measure), \
                self.assertRaisesRegex(ValueError, "transcript or history no longer reproduces"):
            capture_method(self.runtime, None, [self.a, self.b], changed, {rid: witness}, setup=self.setup,
                           synchronize=lambda: None)
        self.assertIsNone(self.runtime.executor.audit)

    def completion_prefix_fixture(self, fault=None, *, protocol=SAMPLING_PROTOCOL):
        import torch

        tail = Request("unrelated-tail", (30,), 10)
        requests = [self.a, self.b, tail]
        draw = PositionSampling(1., 42, "a", protocol).draw(1)
        witness = dict(index=1, prefix_tokens=2, prefix_sha256=digest((10, 1)), actual=2, expected=1,
                       sample_draw=dict(temperature=draw.temperature, uniform=draw.uniform))
        if protocol != SAMPLING_PROTOCOL:
            witness["sample_draw"]["protocol"] = protocol
        archived = {
            arm: {"b": [2], "a": [1, token], tail.request_id: [0]}
            for arm, token in (("ar", 1), ("loopfill", 2))
        }
        by_id = {r.request_id: r for r in requests}
        rows = {rid: dict(prompt_sha256=digest(by_id[rid].prompt), stop="eos") for rid in archived["ar"]}
        pair = dict(arms={arm: dict(turns=rows) for arm in archived},
                    order=list(archived), output_token_ids=archived)
        calls = []

        def result(tokens, reason="eos"):
            return RequestResult(tuple(tokens), reason, 1, 1, 0.1, 0.2)

        def run(received, policy, *, on_complete, on_followup, continuous, prefill_chunk_tokens):
            self.assertIs(requests, received)
            self.assertTrue(continuous)
            self.assertGreater(prefill_chunk_tokens, 0)
            arm = pair["order"][len(calls)]
            calls.append(arm)
            if fault == "order":
                on_complete(self.a, result(archived[arm]["a"]))
            other = Request("b", (99,), 10) if fault == "prompt" else self.b
            on_complete(other, result([0] if fault == "tokens" else [2],
                                      "length" if fault == "stop" else "eos"))
            if arm == "loopfill":
                self.assertEqual(policy(self.a).history.matching_tails((2,), 1, 1), [[()]])
            audit = self.runtime.executor.audit
            audit.write([10, 11, 20], [10, 0 if fault == "readout" else 1, 20])
            token = archived[arm]["a"][1]
            scores = torch.tensor([[-100., 100. if token == 1 else -100., 100. if token == 2 else -100.]] * 2)
            intervals = {}
            select_tokens(scores, [draw, draw], intervals=intervals)
            ids = ["a"] if fault == "batch" else ["a", "b"]
            audit.record(ids, [(10, 11), (20,)][:len(ids)], scores[:len(ids)],
                         samples=[intervals[i] for i in range(len(ids))])
            on_complete(self.a, result(archived[arm]["a"]))
            self.fail("The replay must stop before the unrelated tail completes")

        self.runtime.run = run
        return requests, pair, {"a": witness}, calls

    def test_completion_prefix_runs_the_full_queue_until_selected_turns_complete(self):
        requests, pair, witnesses, calls = self.completion_prefix_fixture()
        receipt = {}
        turns = SimpleNamespace(followup=lambda *_: None)
        traces = capture_method(self.runtime, turns, requests, pair, witnesses,
                                setup=dict(self.setup, warmup=0), synchronize=lambda: None,
                                completion_prefix=receipt)
        self.assertEqual(calls, pair["order"])
        self.assertEqual(receipt, {arm: dict(verified_turns=2, last_completed="a", max_readout_requests=2,
                                           completion_order_sha256=digest(["b", "a"]))
                                   for arm in pair["order"]})
        self.assertTrue(all(traces["a"][arm]["emitted_with_expected_draw"] for arm in pair["order"]))
        self.assertIsNone(self.runtime.executor.audit)

    def test_fixed_cdf_replays_the_archived_draw_without_the_float_sampler(self):
        requests, pair, witnesses, _ = self.completion_prefix_fixture(protocol=FIXED_CDF_PROTOCOL)
        with patch("scripts.replay_specbench_shared_sampling.sample_one",
                   side_effect=AssertionError("FP32 CDF substituted for fixed CDF")):
            traces = capture_method(self.runtime, SimpleNamespace(followup=lambda *_: None),
                                    requests, pair, witnesses, setup=dict(self.setup, warmup=0),
                                    synchronize=lambda: None, completion_prefix={})
        for arm in pair["order"]:
            readout, = traces["a"][arm]["target_readouts"]
            self.assertEqual(readout["independent_sampler_token"], traces["a"][arm]["emitted"])
            self.assertIs(type(readout["sample"]["total_mass"]), int)

    def test_completion_prefix_never_certifies_changed_history_or_missing_readouts(self):
        turns = SimpleNamespace(followup=lambda *_: None)
        for fault in ("order", "prompt", "tokens", "stop", "batch", "readout"):
            with self.subTest(fault=fault):
                requests, pair, witnesses, _ = self.completion_prefix_fixture(fault)
                receipt = {}
                error = "lacks selected target readouts" if fault in ("batch", "readout") else "no longer reproduces"
                with self.assertRaisesRegex(ValueError, error):
                    capture_method(self.runtime, turns, requests, pair, witnesses,
                                   setup=dict(self.setup, warmup=0), synchronize=lambda: None,
                                   completion_prefix=receipt)
                self.assertFalse(receipt)
                self.assertIsNone(self.runtime.executor.audit)
