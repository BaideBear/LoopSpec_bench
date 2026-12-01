from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import importlib.util

from bench.common import digest
from bench.recurrent.runtime import Request
from bench.recurrent.sampling import PositionSampling, select_tokens
from scripts.replay_specbench_shared_sampling import capture, select_examples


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
