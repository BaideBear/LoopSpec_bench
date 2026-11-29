"""PackLoop schedule, rejection, and packed/split equivalence."""
from collections import Counter
from dataclasses import replace
from itertools import count
import os
from pathlib import Path
from random import Random
import sys
from unittest import TestCase, skipUnless
from unittest.mock import patch

from bench.common import UPSTREAM
from bench.recurrent.packloop import PackLoopEOQ, PackLoopFixed
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Lane, Prefill, Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor


class PackLoopTests(TestCase):
    def test_continuation_packs_real_multi_position_blocks_for_two_requests(self):
        requests = [Request("a", (2, 3, 4, 0, 1, 2, 3, 4, 0), 31),
                    Request("b", (3, 4, 0, 1, 2, 3, 4), 21)]

        def predict(prefix, _):
            return Readout((prefix[-1] + 1) % 5)

        traces = []
        for packed in (True, False):
            executor = OracleExecutor(predict)
            result = Runtime(executor, len(requests), 64).run(
                requests, lambda r: PackLoopFixed(r, 4, 1, packed=packed))
            for r in requests:
                self.assertEqual(result.requests[r.request_id].tokens,
                                 tuple((r.prompt[-1] + n + 1) % 5 for n in range(r.max_new_tokens)))
            self.assertEqual(result.max_forward_requests, 2)
            self.assertFalse(executor.prompts or executor.nodes)
            self.assertTrue(any(
                set(k[0] for k, n in widths.items() if n > 1) == {"a", "b"}
                for widths in (Counter((lane.key[0], lane.loop) for lane in batch)
                               for batch in executor.batches)
            ))
            self.assertTrue(any(
                loop >= 1 and count >= 3
                for batch in executor.batches
                for (_, loop), count in Counter((lane.key[0], lane.loop) for lane in batch).items()
            ))
            self.assertTrue(all(lane.pack is packed for batch in executor.batches for lane in batch))
            traces.append(([[replace(lane, pack=False) for lane in b] for b in executor.batches],
                           executor.commits, executor.discarded))
        self.assertEqual(*traces)

    def test_deeper_greedy_readout_replaces_wrong_shallow_token_before_target(self):
        def target(prefix, _):
            return Readout(prefix[-1] + 1)

        class DepthOracle(OracleExecutor):
            def advance(self, batch):
                reads = super().advance(batch)
                for lane in batch:
                    if lane.readout == "draft" and lane.loop == 0 and lane.token == 10:
                        reads[lane.key] = Readout(99)
                return reads

        req = Request("a", (30, 9), 7)
        executor = DepthOracle(target)
        result = Runtime(executor, 1, 32).run(
            [req], lambda r: PackLoopFixed(r, 4, 1, cadence=1, copy_proposals=False))
        self.assertEqual(result.requests["a"].tokens, tuple(range(10, 17)))
        wrong, = [lane for lane in executor.batches[1] if lane.token == 99]
        self.assertIn(wrong.key, executor.discarded)
        self.assertEqual(executor.commits[:2], [(), ()])
        replacement, = [lane for lane in executor.batches[2] if lane.token == 11]
        self.assertEqual((replacement.position, replacement.loop), (wrong.position, 0))
        self.assertNotEqual(replacement.key, wrong.key)
        self.assertFalse(any(lane.key == wrong.key for batch in executor.batches[2:] for lane in batch))

    def test_rejections_eos_and_tail_drain_against_independent_ar(self):
        rng = Random(209)
        for case in range(40):
            depth = rng.randrange(2, 9)
            draft = rng.randrange(1, depth)
            width = rng.randrange(1, 9)
            cadence = rng.randrange(1, 9)
            requests = [Request(f"{case}:{i}", tuple(rng.randrange(11) for _ in range(3 + i)),
                                rng.randrange(1, 25), frozenset({i}) if i else frozenset())
                        for i in range(3)]

            def predict(prefix, kind):
                token = (sum(prefix) + prefix[-1] + len(prefix)) % 11
                return Readout((token + (kind != "target" and sum(prefix) % 3 == 0)) % 11)

            executor = OracleExecutor(predict)
            result = Runtime(executor, 3, 200).run(
                requests, lambda r: PackLoopFixed(r, depth, draft, width=width, cadence=cadence,
                                                  screen_all=(case % 2 == 0)))
            for r in requests:
                expected = Runtime(OracleExecutor(predict), 1, 1).run([r], lambda r: GreedyPipeline(r, depth))
                with self.subTest(case=case, request=r.request_id):
                    actual, ar = result.requests[r.request_id], expected.requests[r.request_id]
                    self.assertEqual((actual.tokens, actual.stop), (ar.tokens, ar.stop))
            self.assertFalse(executor.prompts or executor.nodes)


class PackLoopEOQTests(TestCase):
    @staticmethod
    def frontier(scheduler, name, backlog, *, length=32, shallow=True):
        policy = scheduler.make_policy(Request(name, (1, 2, 3), length))
        policy.start(4)
        for _ in range(backlog - 1 + shallow):
            policy._birth(4, policy.frontier[-1])
        for cell in policy.frontier[:backlog]:
            cell.completed = scheduler.draft_depth
        return policy

    def test_batch_mean_gates_all_requests_with_one_real_threshold(self):
        costs = [0.4, 0.9375]
        eoq = PackLoopEOQ(4, 1, lambda contexts, width: tuple(costs), narrow_at=2, copy_proposals=False)
        a, b = self.frontier(eoq, "a", 4), self.frontier(eoq, "b", 1)
        eoq.mean_pass_seconds = 1
        held = eoq.plan((a, b))
        self.assertFalse(eoq.last.pipeline)
        self.assertEqual((eoq.last.mean_backlog, eoq.last.width), (2.5, 3))
        self.assertAlmostEqual(eoq.last.threshold, 2.5)
        self.assertTrue(eoq.last.admit_first_deep)
        self.assertEqual([sum(lane.loop == 1 for lane in group) for group in held], [4, 1])

        costs[1] = 1
        held = eoq.plan((a, b))
        self.assertEqual(eoq.last.release, "hold")
        self.assertEqual([[lane.loop for lane in group] for group in held], [[0], [0]])

        costs[0] = 0.399
        pipeline = eoq.plan((a, b))
        self.assertEqual(eoq.last.release, "pipeline")
        self.assertIsNone(eoq.last.threshold)
        self.assertEqual([sum(lane.loop == 1 for lane in group) for group in pipeline], [3, 1])

    def test_time_guard_tracks_oldest_surviving_ready_cell_and_releases_tail(self):
        eoq = PackLoopEOQ(3, 1, lambda contexts, width: (1, 1.6), narrow_at=8, copy_proposals=False)
        eoq.mean_pass_seconds = 1
        a = self.frontier(eoq, "a", 2)
        eoq.plan((a,))
        self.assertEqual(eoq.last.release, "hold")
        self.assertEqual(list(eoq.ready_since.values()), [0, 0])
        eoq.tick = 8
        eoq.plan((a,))
        self.assertEqual(eoq.last.release, "hold")
        eoq.tick = 9
        self.assertTrue(any(lane.loop == 1 for lane in eoq.plan((a,))[0]))
        self.assertEqual(eoq.last.release, "wait")

        tail = self.frontier(eoq, "tail", 2, length=3, shallow=False)
        self.assertEqual([lane.loop for lane in eoq.plan((tail,))[0]], [1, 1])
        self.assertEqual(eoq.last.release, "tail")
        idle = self.frontier(eoq, "idle", 1, shallow=False)
        self.assertEqual([lane.loop for lane in eoq.plan((idle,))[0]], [1])
        self.assertEqual(eoq.last.release, "idle")

    def test_estimators_count_executed_and_rejected_deep_cells(self):
        eoq = PackLoopEOQ(4, 1, lambda contexts, width: (0, 0), narrow_at=2, copy_proposals=False)
        a, b = self.frontier(eoq, "a", 2), self.frontier(eoq, "b", 1)
        a.frontier[0].completed = 2
        lanes = eoq.plan((a, b))
        # The depth-3 prediction at a's head replaces two descendants, only
        # one of which has computed anything on a deep loop this pass.
        for p, group in zip((a, b), lanes, strict=True):
            p.step(group, {lane.key: Readout(9 if lane.loop == 2 else 4)
                           for lane in group if lane.readout is not None})
        self.assertEqual(a.rejected_depths, (2, 1))
        eoq.observe((a, b), lanes, 2)
        self.assertAlmostEqual(eoq.arrival_rate, 1)
        self.assertEqual(eoq.mean_pass_seconds, 2)
        self.assertAlmostEqual(eoq.computed[0], 30 * 0.998 + 2)
        self.assertAlmostEqual(eoq.computed[1], 30 * 0.998 + 1)
        self.assertAlmostEqual(eoq.rejected[0], 3 * 0.998 + 1)
        self.assertAlmostEqual(eoq.rejected[1], 3 * 0.998)
        eoq.observe((a, b), ((), ()), 3)
        self.assertAlmostEqual(eoq.mean_pass_seconds, 2.05)
        self.assertAlmostEqual(eoq.arrival_rate, 0.97)

    def test_device_samples_never_mix_with_host_pass_times(self):
        samples = iter(((), (2, 4), ()))
        eoq = PackLoopEOQ(4, 1, lambda contexts, width: (0.8, 1.0), narrow_at=2,
                          device_pass_times=lambda: next(samples))
        a = self.frontier(eoq, "a", 1)
        eoq.observe((a,), ((),), 100)
        self.assertIsNone(eoq.mean_pass_seconds)
        eoq.plan((a,))
        self.assertTrue(eoq.last.pipeline)
        eoq.observe((a,), ((),), 100)
        self.assertAlmostEqual(eoq.mean_pass_seconds, 2.10)
        eoq.observe((a,), ((),), 0)
        self.assertAlmostEqual(eoq.mean_pass_seconds, 2.10)
        self.assertEqual(eoq.tick, 3)

    def test_adaptive_mixed_batches_match_ar_through_load_changes_and_rejections(self):
        rng = Random(777)
        decisions = set()

        class TracedEOQ(PackLoopEOQ):
            def observe(self, policies, groups, elapsed):
                decisions.add((self.last.release, self.last.width))
                super().observe(policies, groups, elapsed)

        def predict(prefix, kind):
            token = (sum(prefix) + prefix[-1] + len(prefix)) % 5
            return Readout((token + (kind != "target" and sum(prefix) % 4 == 0)) % 5)

        max_mixed = 0
        for case in range(60):
            depth = rng.randrange(2, 9)
            draft = rng.randrange(1, depth)
            requests = [
                Request(str(i), tuple(rng.randrange(5) for _ in range(6 + i)),
                        rng.randrange(2, 25), frozenset({4}) if case % 4 == 1 else frozenset(), i * 2)
                for i in range(5)
            ]
            executor = OracleExecutor(predict)
            ticks = count()
            eoq = TracedEOQ(depth, draft, lambda contexts, width: (1, 2), narrow_at=2, block=8,
                            screen_all=case % 2 == 0)
            runtime = Runtime(executor, 3, 3 * eoq.max_cells_per_request, clock=lambda: next(ticks) * 0.1)
            report = runtime.run(requests, eoq.make_policy, batch_policy=eoq, continuous=True)
            self.assertFalse(executor.prompts or executor.nodes)
            max_mixed = max(max_mixed, report.max_forward_requests)
            for r in requests:
                ar = Runtime(OracleExecutor(predict), 1, 1).run(
                    [replace(r, arrival_tick=0)], lambda p: GreedyPipeline(p, depth)).requests[r.request_id]
                actual = report.requests[r.request_id]
                with self.subTest(case=case, request=r.request_id):
                    self.assertEqual((actual.tokens, actual.stop), (ar.tokens, ar.stop))
        self.assertEqual(max_mixed, 3)
        self.assertIn(("pipeline", 8), decisions)
        self.assertIn(("hold", 3), decisions)
        self.assertTrue(any(reason == "tail" for reason, _ in decisions))


@skipUnless(os.environ.get("RECURRENT_PACKLOOP_OURO"), "Set RECURRENT_PACKLOOP_OURO for the SGLang CUDA test")
class PackLoopOuroTests(TestCase):
    def test_same_cells_use_fewer_prefix_indices_and_keep_all_logits(self):
        import torch

        from bench.recurrent.sglang_ouro import load_sglang_ouro

        self.assertEqual(torch.cuda.device_count(), 1)
        sys.path.insert(0, os.environ.get("RECURRENT_LOOPSPEC_REPO", str(UPSTREAM["loopspec"])))
        try:
            executor = load_sglang_ouro(Path(os.environ["RECURRENT_PACKLOOP_OURO"]), 4, 96, 24)
        finally:
            sys.path.pop(0)
        reqs = (Request("a", (101, 202, 303, 404), 12), Request("b", (505, 606), 12))
        logits, metadata = {}, {}
        for packed in (False, True):
            executor.prefill(tuple(Prefill(r, 4, (1, 2)) for r in reqs))
            logits[packed], metadata[packed] = [], []
            for loop in range(2):
                cells = tuple(Lane((r.request_id, i), (r.request_id, i - 1) if i else None,
                                   len(r.prompt) + i, 700 + i, loop, "draft", topk=0, pack=packed)
                              for r, width in zip(reqs, (3, 2), strict=True) for i in range(width))
                with patch("bench.recurrent.sglang_ouro._readout_batch", wraps=_save_logits(logits[packed])):
                    result = executor.advance(cells)
                self.assertEqual(result.keys(), {lane.key for lane in cells})
                attn = executor.bridge.runner.attn_backend.forward_metadata
                metadata[packed].append((attn.kv_indices.numel(),
                                         attn.qo_indptr.tolist() if attn.qo_indptr is not None else None))
            for r in reqs:
                executor.close(r.request_id)
        self.assertEqual(metadata[False], [(25, None)] * 2)
        self.assertEqual(metadata[True], [(6, [0, 3, 5])] * 2)
        for split, packed in zip(logits[False], logits[True], strict=True):
            self.assertEqual(split.shape[0], 5)
            torch.testing.assert_close(packed, split, rtol=8e-3, atol=0.12)
            self.assertTrue(torch.equal(packed.argmax(dim=-1), split.argmax(dim=-1)))
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))


def _save_logits(destination):
    from bench.recurrent.ouro import _readout_batch

    def save(logits, lanes):
        destination.append(logits.float().cpu())
        return _readout_batch(logits, lanes)

    return save
