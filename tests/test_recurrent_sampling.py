from dataclasses import replace
from unittest import TestCase, skipIf, skipUnless

from bench.common import digest
from bench.recurrent.benchmark import run_pair, sampled_requests
from bench.recurrent.logit_audit import sampled_divergences
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, PositionSampling, SampleDraw, select_tokens
from test_recurrent_runtime import OracleExecutor

try:
    import torch
except ImportError:
    torch = None


class StreamTests(TestCase):
    def test_first_divergence_uses_prefix_and_actual_emitted_choice(self):
        request = Request("a", (3, 4), 2, sampling=PositionSampling(0.7, 8, "a"))
        draw = request.sampling.draw(1)
        prefix_hash = digest((3, 4, 5))

        def event(prefix, draw, sampled_token):
            return dict(request_id="a", prefix_sha256=prefix, prefix_tokens=3,
                        sample=dict(uniform=draw.uniform, temperature=draw.temperature, token=sampled_token))

        ar_events = [event(prefix_hash, draw, 6)]
        spec_events = [event(digest((3, 4, 9)), draw, 7), event(prefix_hash, draw, 8),
                       event(prefix_hash, request.sampling.draw(0), 7)]
        got, = sampled_divergences([request], [(5, 6)], [(5, 7)], [1], ar_events, spec_events)
        self.assertEqual((got["index"], got["prefix_sha256"]), (1, prefix_hash))
        self.assertTrue(got["ar"]["emitted_with_expected_draw"])
        self.assertFalse(got["loopfill"]["emitted_with_expected_draw"])
        self.assertEqual(got["loopfill"]["readouts"], spec_events[1:])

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
    def test_fixed_cdf_preserves_draws_and_exact_half_open_intervals(self):
        legacy = PositionSampling(1, 12, "same-stream")
        fixed = replace(legacy, protocol=FIXED_CDF_PROTOCOL)
        self.assertEqual(legacy.draw(1).uniform, fixed.draw(1).uniform)
        logits = torch.tensor([[float("-inf"), 0, float("-inf"), 0]] * 3)
        draws = [SampleDraw(1, u, FIXED_CDF_PROTOCOL) for u in (0, .5, 1 - 2**-24)]
        intervals = {}
        self.assertEqual(select_tokens(logits, draws, intervals=intervals).flatten().tolist(), [1, 3, 3])
        self.assertEqual(intervals[1]["target_mass"], intervals[1]["lower_mass"])
        self.assertEqual(intervals[2]["total_mass"], 1 << 45)
        self.assertEqual(intervals[2]["target_mass"], (1 << 45) - (1 << 21))

    def check_cdf_row_layout(self, device):
        rng = torch.Generator().manual_seed(613)
        logits = torch.randn(48, 65536, generator=rng).to(device=device, dtype=torch.bfloat16)
        stream = PositionSampling(1, 25, "layout", FIXED_CDF_PROTOCOL)
        draw = stream.draw(3)
        expected = {}
        select_tokens(logits[13:14], [draw], intervals=expected)
        for width in (2, 4, 17, 48):
            with self.subTest(device=device, width=width):
                row = width // 2
                scores = logits[:width].clone()
                scores[row] = logits[13]
                intervals = {}
                select_tokens(scores, [stream.draw(i + 19) if i != row else draw for i in range(width)],
                              intervals=intervals)
                self.assertEqual(intervals[row], expected[0])

    def test_fixed_cdf_is_independent_of_cpu_row_layout(self):
        self.check_cdf_row_layout("cpu")

    @skipUnless(torch is not None and torch.cuda.is_available(), "CUDA sampler replay requires a visible GPU")
    def test_fixed_cdf_is_independent_of_cuda_row_layout(self):
        self.check_cdf_row_layout("cuda")

    def test_cdf_boundaries_zero_probability_and_mixed_temperatures(self):
        from math import log

        z = float("-inf")
        logits = torch.tensor([[z, 0, z, 0, z]] * 5 + [[log(3), 0, z, z, z]] * 2)
        draws = (SampleDraw(1, 0), SampleDraw(1, 0.5 - 2**-24), SampleDraw(1, 0.5),
                 SampleDraw(1, 1 - 2**-24), None, SampleDraw(0.5, 0.75), SampleDraw(2, 0.75))
        expected = [1, 1, 3, 3, 1, 0, 1]
        self.assertEqual(select_tokens(logits, draws).flatten().tolist(), expected)
        intervals = {}
        self.assertEqual(select_tokens(logits, draws, intervals=intervals).flatten().tolist(), expected)
        self.assertEqual(set(intervals), {0, 1, 2, 3, 5, 6})
        self.assertEqual(intervals[2], dict(temperature=1, uniform=0.5, token=3, target_mass=1.0,
                                            lower_mass=1.0, upper_mass=2.0, total_mass=2.0))
        self.assertEqual(intervals[5]["lower_mass"], 0.0)
        for event in intervals.values():
            self.assertLessEqual(event["lower_mass"], event["target_mass"])
            self.assertLess(event["target_mass"], event["upper_mass"])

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
