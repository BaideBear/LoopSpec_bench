from dataclasses import replace
from unittest import TestCase, skipIf

from bench.recurrent.benchmark import run_pair, sampled_requests
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.sampling import PositionSampling, SampleDraw, select_tokens
from test_recurrent_runtime import OracleExecutor

try:
    import torch
except ImportError:
    torch = None


class StreamTests(TestCase):
    def test_stream_ids_survive_batch_reorder_and_distinguish_replicas(self):
        records = {"one": ((1, 2), ()), "two": ((3,), ())}
        first = sampled_requests(("one", "two", "one"), records, 5, 1.0, 812)
        second = sampled_requests(("two", "one", "one"), records, 5, 1.0, 812)
        self.assertEqual({r.request_id: r for r in first}, {r.request_id: r for r in second})
        self.assertNotEqual(first[0].sampling.draw(0), first[2].sampling.draw(0))
        self.assertNotEqual(first[0].sampling.draw(0), first[0].sampling.draw(1))
        self.assertNotEqual(first[0].sampling.draw(0), replace(first[0].sampling, seed=813).draw(0))

    def test_unaware_policy_and_executor_are_rejected_before_admission(self):
        request = Request("a", (1,), 2, sampling=PositionSampling(1, 9, "a"))
        executor = OracleExecutor()
        runtime = Runtime(executor, 1, 1)
        with self.assertRaisesRegex(ValueError, "compatible policy and executor"):
            runtime.run([request], lambda r: GreedyPipeline(r, 3))
        executor.supports_position_sampling = True
        with self.assertRaisesRegex(ValueError, "compatible policy and executor"):
            runtime.run([request], lambda r: GreedyPipeline(r, 3, (1,)))
        self.assertEqual(executor.admissions, [])


@skipIf(torch is None, "CDF tests require PyTorch")
class SamplingTests(TestCase):
    def test_cdf_boundaries_zero_probability_and_mixed_temperatures(self):
        from math import log

        z = float("-inf")
        logits = torch.tensor([[z, 0, z, 0, z]] * 5 + [[log(3), 0, z, z, z]] * 2)
        draws = (SampleDraw(1, 0), SampleDraw(1, 0.5 - 2**-24), SampleDraw(1, 0.5),
                 SampleDraw(1, 1 - 2**-24), None, SampleDraw(0.5, 0.75), SampleDraw(2, 0.75))
        self.assertEqual(select_tokens(logits, draws).flatten().tolist(), [1, 1, 3, 3, 1, 0, 1])

    def test_rejection_burst_and_output_index_with_real_readout(self):
        from bench.recurrent.ouro import _prefill_readouts, _readout_batch

        class Scripted:
            uniforms = (0.9, 0.85, 0.93, 0.88, 0.86, 0.81, 0.84, 0.95)

            def draw(self, index):
                return SampleDraw(1, self.uniforms[index])

        chain = {9: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8}

        def logits(prefix, draft=False):
            next_token = chain.get(prefix[-1], 1)
            scores = torch.full((27,), float("-inf"))
            if draft and next_token == 6:
                scores[25], scores[26] = 2, 0
            elif draft:
                scores[next_token], scores[25] = 2, 0
            else:
                scores[next_token], scores[0] = 0, 1
            return scores

        class TensorOracle(OracleExecutor):
            supports_position_sampling = True

            def prefill(self, batch):
                super().prefill(batch)
                return _prefill_readouts(torch.stack([logits(p.request.prompt) for p in batch]), batch)

            def advance(self, batch):
                super().advance(batch)
                lanes = [lane for lane in batch if lane.readout is not None]
                if not lanes:
                    return {}
                for lane in lanes:
                    if lane.readout == "target":
                        index = lane.position + 1 - len(self.prompts[lane.key[0]])
                        if lane.sample != Scripted().draw(index):
                            raise AssertionError("Target draw differs from the output position")
                    elif lane.sample is not None:
                        raise AssertionError("Draft was assigned a target draw")
                return _readout_batch(torch.stack([logits(self.nodes[lane.key][0], lane.readout == "draft")
                                                  for lane in lanes]), lanes)

        a = Request("a", (8, 9), 8, sampling=Scripted())
        b = Request("b", (12, 14, 9), 5, sampling=Scripted())
        history = ((8, 9, 1, 10, 11), (9, 1, 2, 3, 4, 12))
        executor = TensorOracle()
        runtime = Runtime(executor, 2, 34)
        first = runtime.run([a, b], lambda r: LoopFill(r, 3, (1,), history=history))
        ar = runtime.run([a, b], lambda r: GreedyPipeline(r, 3))
        reversed_fill = runtime.run([b, a], lambda r: LoopFill(r, 3, (1,), history=history))
        for result in (first, ar, reversed_fill):
            self.assertEqual(result.requests["a"].tokens, tuple(range(1, 9)))
            self.assertEqual(result.requests["b"].tokens, tuple(range(1, 6)))
        self.assertNotEqual(logits(a.prompt).argmax().item(), first.requests["a"].tokens[0])
        self.assertGreater(first.mixed_forwards, 0)
        self.assertTrue(executor.discarded)
        self.assertTrue(any((2, 3, 4) == c[:3] for c in executor.commits))
        self.assertFalse(executor.nodes or executor.prompts)

    def test_sampled_benchmark_cannot_publish_greedy_or_strict_speedup(self):
        class CoupledOracle(OracleExecutor):
            supports_position_sampling = True

            @staticmethod
            def default_prediction(prefix, kind):
                token = (sum(prefix) + 7) % 31
                return Readout(token, ((token, 0.9),) if kind == "draft" else ())

        request = Request("a", (1, 8), 5, sampling=PositionSampling(1, 17, "a"))
        runtime = Runtime(CoupledOracle(), 1, 17)
        pair = run_pair(runtime, [request], None, "loopfill", 1, 0, lambda: None, lambda: 0, lambda: None)
        self.assertTrue(pair["shared_ar_match"])
        self.assertIsNone(pair["both_arms_hf_match"])
        self.assertFalse(pair["strict_match"])
        self.assertIsNone(pair["strict_decode_speedup"])
        self.assertIsNone(pair["strict_batch_speedup"])
        with self.assertRaisesRegex(ValueError, "no greedy AR reference"):
            run_pair(runtime, [request], [()], "loopfill", 1, 0, lambda: None, lambda: 0, lambda: None)

    def test_greedy_emission_diagnostics_do_not_publish_timing_ratios(self):
        request = Request("a", (1, 8, 11), 5)

        def predict(prefix, kind):
            token = (sum(prefix) + 7) % 31
            return Readout(token, ((token, 0.9),) if kind == "draft" else ())

        runtime = Runtime(OracleExecutor(predict), 1, 17)
        expected = runtime.run([request], lambda r: GreedyPipeline(r, 4)).requests["a"].tokens
        pair = run_pair(runtime, [request], [expected], "loopfill", 1, 0,
                        lambda: None, lambda: 0, lambda: None, loopfill={"audit_emissions": True})
        self.assertTrue(pair["strict_match"])
        self.assertIsNone(pair["strict_batch_speedup"])
        events = pair["arms"]["loopfill"]["loopfill_emissions"]["a"]
        self.assertEqual([event["token"] for event in events], list(expected[1:]))
        self.assertFalse(events[-1]["has_next_input"])
