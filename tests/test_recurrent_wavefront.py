from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.wavefront import WaveFront
from test_recurrent_runtime import OracleExecutor

try:
    import torch
except ImportError:
    torch = None

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party/wavefront-decoding"


def predict(prefix, draft=False):
    token = (sum(prefix) + len(prefix) * 7) % 13
    if draft and (sum(prefix) + len(prefix)) % 4 == 0:
        return (token + 1) % 13
    return token


def native_scheduler():
    # Load the scheduler without the package's optional model backends.
    package = ModuleType("_pinned_wavefront_decoding")
    package.__path__ = [str(UPSTREAM / "src/decoding")]
    with patch.dict(sys.modules, {package.__name__: package}):
        return import_module(f"{package.__name__}.scheduler_batch").generate_wavefront_batch


class NativeOracleCache:
    nbytes = 0

    def __init__(self, prompts):
        self.tokens = [dict(enumerate(prompt)) for prompt in prompts]
        self.rollbacks = []

    def drop_positions_at_and_after(self, idx, position):
        self.tokens[idx] = {p: v for p, v in self.tokens[idx].items() if p < position}
        self.rollbacks.append((idx, position))


class NativeOracleBlocks:
    def __init__(self):
        self.trace = []
        self.cache = None

    def prefill(self, prompts):
        prompts = prompts.tolist()
        self.cache = NativeOracleCache(prompts)
        return self.cache, torch.nn.functional.one_hot(torch.tensor([predict(p) for p in prompts]), 13)

    def prelude_union(self, ids, rows, cache):
        for index, row in zip(ids, rows, strict=True):
            cache.tokens[index][row.position] = row.token_id

    def advance_union(self, ids, rows, cache):
        self.trace.append(tuple((idx, r.position, r.step, r.token_id) for idx, r in zip(ids, rows, strict=True)))
        for row in rows:
            row.step += 1

    def coda_argmax_union(self, ids, rows, cache):
        return [predict(tuple(cache.tokens[idx][p] for p in range(r.position + 1)), r.role == "draft")
                for idx, r in zip(ids, rows, strict=True)]


@skipUnless(torch is not None and (UPSTREAM / "src/decoding/scheduler_batch.py").is_file(),
            "Requires PyTorch and the pinned WaveFront submodule")
class WaveFrontTraceTests(TestCase):
    def test_heterogeneous_batch_matches_native_single_request_traces(self):
        generate_wavefront_batch = native_scheduler()
        requests = [
            Request("a", (2, 3, 5), 23),
            Request("b", (11,), 18),
            Request("c", (1, 1, 2, 3, 5, 8), 20),
        ]
        for total, draft in ((4, 1), (4, 2), (4, 3), (8, 2)):
            with self.subTest(total=total, draft=draft):
                executor = OracleExecutor(lambda prefix, role: Readout(predict(prefix, role == "draft")))
                policies = {r.request_id: WaveFront(r, total, draft) for r in requests}
                result = Runtime(executor, 3, total * 3).run(requests, lambda r: policies[r.request_id])
                self.assertGreater(result.mixed_forwards, 0)
                self.assertTrue(sum(p.rejections for p in policies.values()))
                self.assertTrue(sum(p.acceptances for p in policies.values()))
                for r in requests:
                    with self.subTest(request=r.request_id):
                        blocks = NativeOracleBlocks()
                        trace = generate_wavefront_batch(
                            blocks, torch.tensor([r.prompt]), r.max_new_tokens,
                            SimpleNamespace(T_total=total, T_draft=draft), emus=None,
                        ).per_seq[0]
                        planned = [tuple((0, row.position, row.loop, row.token) for row in batch
                                         if row.key[0] == r.request_id) for batch in executor.batches]
                        got = result.requests[r.request_id]
                        self.assertEqual([rows for rows in planned if rows], blocks.trace)
                        self.assertEqual(got.tokens, tuple(trace.tokens))
                        self.assertEqual(got.loop_steps, trace.n_r_calls)
                        self.assertEqual(policies[r.request_id].acceptances, trace.n_drafts_accepted)
                        self.assertEqual(policies[r.request_id].rejections, trace.n_rollback_events)

    def test_fixed_batch_matches_native_union_with_desynchronized_rejections(self):
        # The pinned batch scheduler has one fixed output budget and no EOS.
        prompts = [(2, 3, 5), (7, 11, 1), (1, 1, 2)]
        budget = 24
        requests = [Request(str(i), prompt, budget) for i, prompt in enumerate(prompts)]
        generate_wavefront_batch = native_scheduler()
        for total, draft in ((4, 1), (4, 2), (8, 2)):
            with self.subTest(total=total, draft=draft):
                blocks = NativeOracleBlocks()
                native = generate_wavefront_batch(
                    blocks, torch.tensor(prompts), budget, SimpleNamespace(T_total=total, T_draft=draft), emus=None,
                )
                executor = OracleExecutor(lambda prefix, role: Readout(predict(prefix, role == "draft")))
                policies = {r.request_id: WaveFront(r, total, draft) for r in requests}
                result = Runtime(executor, len(requests), total * len(requests)).run(
                    requests, lambda r: policies[r.request_id],
                )
                planned = [tuple((int(row.key[0]), row.position, row.loop, row.token) for row in batch)
                           for batch in executor.batches]
                self.assertEqual(planned, blocks.trace)
                self.assertEqual(result.forwards, native.n_r_calls)
                self.assertEqual(result.max_width, native.r_union_max)
                self.assertEqual(sum(map(len, planned)), native.r_union_total)
                self.assertGreater(result.mixed_forwards, 0)
                self.assertEqual(result.max_forward_requests, len(requests))
                self.assertTrue(any(len({lane[0] for lane in tick}) < len(requests) for tick in planned))
                self.assertGreater(len({seq.n_rollback_events for seq in native.per_seq}), 1)
                self.assertTrue(blocks.cache.rollbacks)
                for r, trace in zip(requests, native.per_seq, strict=True):
                    observed, policy = result.requests[r.request_id], policies[r.request_id]
                    self.assertEqual(observed.tokens, tuple(trace.tokens))
                    self.assertEqual(observed.loop_steps, trace.n_r_calls)
                    self.assertEqual(policy.acceptances, trace.n_drafts_accepted)
                    self.assertEqual(policy.rejections, trace.n_rollback_events)
                    self.assertEqual(policy.acceptances + policy.rejections, trace.n_drafts_proposed)
                self.assertFalse(executor.nodes or executor.prompts)

    def test_eos_closes_only_the_owning_wave(self):
        first = predict((3, 6))
        requests = [Request("eos", (3, 6), 11, frozenset({first})), Request("length", (2,), 7)]
        executor = OracleExecutor(lambda prefix, role: Readout(predict(prefix, role == "draft")))
        result = Runtime(executor, 2, 8).run(requests, lambda r: WaveFront(r, 4, 1))
        self.assertEqual(result.requests["eos"].tokens, (first,))
        self.assertEqual(result.requests["eos"].loop_rows, 0)
        self.assertEqual(len(result.requests["length"].tokens), 7)
        self.assertFalse(executor.nodes)
