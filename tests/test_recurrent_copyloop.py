import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from bench.common import UPSTREAM as REPOSITORIES
from bench.recurrent.copyloop import CopyLoop
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor


UPSTREAM = (Path(__file__).resolve().parents[1] /
            "third_party/copyloop/src/copyloop/_backends/ouro14/sglang_recurrent/loopspec/chain_pipeline.py")


def predict(prefix, role, variation):
    token = (prefix[-1] + 1) % 4
    perturb = (len(prefix) + variation) % 13
    if role == "q1" and perturb < 3:
        return (token + 1) % 4
    if role in ("q2", "final") and perturb == 5:
        return (token + 2) % 4
    return token


class Packed(OracleExecutor):
    def __init__(self, schedule, variation=int):
        super().__init__()
        self.schedule, self.variation = schedule, variation

    def prefill(self, batch):
        super().prefill(batch)
        return {r.request.request_id: Readout(predict(r.request.prompt, "final", self.variation(r.request.request_id)))
                for r in batch}

    def advance(self, batch):
        result = super().advance(batch)
        for row in batch:
            role = self.schedule.endpoint_kinds.get(row.loop)
            if role is not None:
                assert row.readout == ("target" if role == "final" else "draft")
                result[row.key] = Readout(predict(self.nodes[row.key][0], role, self.variation(row.key[0])))
            else:
                assert row.readout is None
        return result


@skipUnless(UPSTREAM.is_file(), "Initialize the pinned CopyLoop submodule for differential tests")
class CopyLoopTraceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        from third_party.copyloop.src.copyloop._backends.ouro14.sglang_recurrent.loopspec.chain_pipeline import (
            continue_chains,
        )
        from third_party.copyloop.src.copyloop._backends.ouro14.sglang_recurrent.loopspec.pipeline import (
            PipelineResult, PipelineSchedule,
        )

        cls.continue_chains = staticmethod(continue_chains)
        cls.PipelineResult, cls.PipelineSchedule = PipelineResult, PipelineSchedule

    def reference(self, req, schedule, variation, shallow, cap):
        result_type = self.PipelineResult

        class Native:
            def __init__(self):
                self.schedule, self.metrics = schedule, {}
                self.request = SimpleNamespace(prompt_ids=list(req.prompt))
                self.paths, self.trace = {}, []

            def should_stop(self, output):
                return output[-1] in req.eos_ids

            def forward(self, lanes):
                self.trace.append(tuple((r.stage, r.index, r.token, r.branch, r.parent_branch) for r in lanes))
                for r in lanes:
                    if r.stage == 0:
                        parent = req.prompt if r.parent_branch is None else self.paths[r.parent_branch]
                        self.paths[r.branch] = parent + (r.token,)
                result = []
                for r in lanes:
                    role = schedule.endpoint_kinds.get(r.stage + schedule.step_size - 1)
                    token = predict(self.paths[r.branch], role, variation)
                    proposed = role == "q1" or (role == "q2" and token != r.first_token)
                    result.append(result_type(r.branch, token, proposed))
                return result

            def retain_branches(self, lanes):
                pass

        native = Native()
        first = predict(req.prompt, "final", variation)
        with patch.dict(os.environ, LOOPSPEC_CHAIN_FLATTEN="1",
                        LOOPSPEC_CHAIN_TRUNCATE="shallow" if shallow else "", LOOPSPEC_CHAIN_W_CAP=str(cap)):
            gold = (first,) if first in req.eos_ids else tuple(self.continue_chains(first, req.max_new_tokens, native))
        return gold, native

    def assert_reference(self, executor, result, policy, native, gold):
        req = policy.request
        actual_trace = []
        for batch in executor.batches:
            local = [row for row in batch if row.key[0] == req.request_id]
            if local and local[0].loop % policy.stride == 0:
                actual_trace.append(tuple((r.loop, r.position - len(req.prompt) + 1,
                                           r.token, r.key[1], None if r.parent is None else r.parent[1])
                                          for r in local))
        self.assertEqual(result.tokens, gold)
        self.assertEqual(actual_trace, native.trace)
        self.assertEqual(result.loop_steps, policy.stride * len(native.trace))
        self.assertEqual(policy.truncations, native.metrics.get("chain_truncation_events", 0))
        self.assertEqual(policy.overflow_events, native.metrics.get("chain_overflow_events", 0))
        self.assertEqual(policy.serialized_frontiers, native.metrics.get("chain_serialized_frontier_steps", 0))

    def test_grouped_frontiers_and_commits_match_pinned_copyloop(self):
        requests = [
            Request("0", (0, 1, 2, 3) * 3 + (0, 1), 24),
            Request("1", (0, 1, 2, 3, 0, 1, 2, 3, 0), 28),
            Request("2", (2, 3, 0, 2, 3, 0, 1), 17),
            Request("3", (1, 3, 0, 1), 28, frozenset({3})),
        ]
        for stride, second, shallow, cap in (
            (1, None, True, 80), (2, None, True, 80), (1, 2, True, 80),
            (1, None, False, 80), (4, None, True, 80),
        ):
            with self.subTest(stride=stride, second=second, shallow=shallow, cap=cap):
                schedule = self.PipelineSchedule(4, stride, second, 6)
                lookup = {r.request_id: CopyLoop(r, 4, stride, second, width_cap=cap,
                                                 shallow_truncate=shallow) for r in requests}
                packed = Packed(schedule)
                report = Runtime(packed, len(requests), schedule.max_rows * len(requests)).run(
                    requests, lambda r: lookup[r.request_id])
                self.assertGreater(report.mixed_forwards, 0)

                for req in requests:
                    gold, native = self.reference(req, schedule, int(req.request_id), shallow, cap)
                    with self.subTest(request=req.request_id):
                        self.assert_reference(packed, report.requests[req.request_id], lookup[req.request_id], native, gold)
                if shallow and stride < 4:
                    self.assertGreater(sum(policy.truncations for policy in lookup.values()), 0)
                self.assertLess(packed.commits.count(()), len(packed.commits))
                self.assertFalse(packed.nodes)

    def test_overflow_serializes_per_request_but_preserves_cross_request_batching(self):
        requests = [Request(name, (0, 1), 23) for name in ("a", "b")]
        cap = 80
        for stride in (1, 2):
            with self.subTest(stride=stride):
                schedule = self.PipelineSchedule(8 * stride, stride, 2, 6)
                policies = {r.request_id: CopyLoop(r, schedule.stages, stride, 2, width_cap=cap) for r in requests}
                packed = Packed(schedule, variation=lambda _: 0)
                report = Runtime(packed, len(requests), 2 * cap).run(requests, lambda r: policies[r.request_id])
                self.assertEqual(report.max_forward_requests, len(requests))
                self.assertEqual(report.forwards, report.mixed_forwards)
                self.assertEqual(report.max_width, 2 * 78)
                self.assertFalse(packed.nodes or packed.prompts)
                for req in requests:
                    gold, native = self.reference(req, schedule, 0, True, cap)
                    self.assertEqual(native.metrics["chain_serialized_frontier_steps"], 1)
                    self.assert_reference(packed, report.requests[req.request_id], policies[req.request_id], native, gold)

    def test_overflow_fits_a_physical_lease_smaller_than_its_live_frontier(self):
        req = Request("wide", (0, 1), 23)
        schedule = self.PipelineSchedule(8, 1, 2, 6)
        policy = CopyLoop(req, 8, 1, 2)
        packed = Packed(schedule, variation=lambda _: 0)
        result = Runtime(packed, 1, 78).run([req], lambda _: policy)
        self.assertEqual(result.max_width, 78)
        gold, native = self.reference(req, schedule, 0, True, 80)
        self.assert_reference(packed, result.requests[req.request_id], policy, native, gold)

    @skipUnless(os.environ.get("RECURRENT_COPYLOOP_OVERFLOW_OURO"),
                "Set RECURRENT_COPYLOOP_OVERFLOW_OURO for the native CUDA overflow regression")
    def test_cuda_overflow_matches_unsplit_model_readouts_and_committed_kv(self):
        from hashlib import sha256

        import torch

        from bench.recurrent.sglang_ouro import load_sglang_ouro

        class Unsplit(CopyLoop):
            split_frontier = None

        class CudaReplay(Packed):
            def __init__(self, schedule, arena):
                super().__init__(schedule, variation=lambda _: 0)
                self.arena = arena
                self.pool = arena.bridge.runner.token_to_kv_pool
                self.layer_ids = [a.layer_id for a in arena.model.attention_layers["recurrent"]]
                self.native_readouts = {}
                self.committed_kv = {}
                self.retentions = []

            def poison_lease(self, value):
                index = torch.tensor(self.arena._slot_ids, device=self.arena.device)
                for layer in self.layer_ids:
                    for buffer in self.pool.get_kv_buffer(layer):
                        buffer.index_fill_(0, index, value)

            def prefill(self, batch):
                self.native_readouts.update(self.arena.prefill(batch))
                return super().prefill(batch)

            def advance(self, batch):
                real = self.arena.advance(batch)
                for lane in batch:
                    if lane.readout is not None:
                        self.native_readouts[lane.key, lane.loop] = real[lane.key]
                return super().advance(batch)

            def retain(self, retention):
                if retention.verified:
                    slots = [self.arena.sequences[rid].nodes[rid, step].slot for rid, step in retention.verified]
                    physical = torch.tensor([self.arena._slot_ids[loop * self.arena.capacity + slot]
                                             for loop in range(self.arena.depth) for slot in slots],
                                            device=self.arena.device)
                    self.committed_kv[retention.verified] = tuple(
                        sha256(kv.index_select(0, physical).cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
                        for layer in self.layer_ids for kv in self.pool.get_kv_buffer(layer)
                    )
                self.retentions.append(retention)
                self.arena.retain(retention)
                super().retain(retention)

            def close(self, request_id):
                self.arena.close(request_id)
                super().close(request_id)

        self.assertEqual(torch.cuda.device_count(), 1)
        model = Path(os.environ["RECURRENT_COPYLOOP_OVERFLOW_OURO"])
        cap, rows = 80, 2 * 81
        requests = [Request(rid, (0, 1), 23) for rid in ("a", "b")]
        sys.path.insert(0, str(REPOSITORIES["loopspec"]))
        try:
            arena = load_sglang_ouro(model, 16, 256, rows, deterministic=True)
            for stride in (2, 1):
                with self.subTest(stride=stride):
                    depth = 8 * stride
                    schedule = self.PipelineSchedule(depth, stride, 2, 6)
                    # Stride one uses only the first eight timelines of the same lease.
                    arena.depth = depth

                    def replay(policy_type, width, fill):
                        execution = CudaReplay(schedule, arena)
                        policies = {r.request_id: policy_type(r, depth, stride, 2, width_cap=cap) for r in requests}
                        with torch.inference_mode():
                            execution.poison_lease(fill)
                            result = Runtime(execution, 2, width).run(requests, lambda r: policies[r.request_id])
                        self.assertFalse(arena.sequences)
                        self.assertEqual(sorted(arena.free), list(range(arena.capacity)))
                        self.assertEqual(result.forwards, result.mixed_forwards)
                        self.assertEqual(result.max_forward_requests, 2)
                        return execution, result, policies

                    split, narrow, policies = replay(CopyLoop, 2 * 78, -0.75)
                    full, wide, _ = replay(Unsplit, rows, 0.5)
                    self.assertEqual((narrow.max_width, wide.max_width), (2 * 78, rows))
                    self.assertGreater(narrow.forwards, wide.forwards)
                    self.assertEqual(split.retentions, full.retentions)
                    self.assertTrue(split.committed_kv)
                    self.assertEqual(split.committed_kv, full.committed_kv)
                    self.assertEqual(split.native_readouts, full.native_readouts)
                    for req in requests:
                        gold, native = self.reference(req, schedule, 0, True, cap)
                        self.assertEqual(native.metrics["chain_serialized_frontier_steps"], 1)
                        self.assert_reference(split, narrow.requests[req.request_id], policies[req.request_id],
                                              native, gold)
                        self.assertEqual(wide.requests[req.request_id].tokens, gold)
                    print(f"stride={stride} max_rows={narrow.max_width}/{wide.max_width} "
                          f"mixed_forwards={narrow.mixed_forwards}/{wide.mixed_forwards} "
                          f"committed_rounds={len(split.committed_kv)}")
        finally:
            sys.path.pop(0)

    def test_single_admission_cap_does_not_follow_flatten_cap(self):
        req = Request("a", (0, 1, 2, 3, 0, 1), 16)
        policy = CopyLoop(req, 4, 1, width_cap=2)
        policy.start(2)
        self.assertEqual([lane.token for lane in policy.plan()], [2, 3, 0, 1, 2])
        self.assertEqual(policy.overflow_events, 0)
