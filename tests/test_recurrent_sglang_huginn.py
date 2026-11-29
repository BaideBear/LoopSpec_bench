"""Exercise Huginn's role routing without CUDA, with an explicit KV oracle."""
from types import SimpleNamespace
from unittest import TestCase, skipIf

try:
    import torch
except ImportError:
    torch = None

from bench.recurrent.benchmark import HUGINN_DEPTH, policy_for
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime


class _RecordingBridge:
    def __init__(self, test):
        self.test = test
        self.written = {}
        self.coda_decode = []

    @staticmethod
    def full_prompt(prompts, paths):
        return list(zip(prompts, paths, strict=True))

    def _prefill(self, role, batch):
        for tokens, slots in batch:
            for i, (token, slot) in enumerate(zip(tokens, slots, strict=True)):
                self.written[role, slot] = (i, token)

    def _decode(self, role, rows):
        for row in rows:
            self.written[role, row.kv_path[-1]] = (row.position, row.token)
        for row in rows:
            for i, slot in enumerate(row.kv_path):
                self.test.assertIn((role, slot), self.written)
                self.test.assertEqual(self.written[role, slot][0], i)

    @staticmethod
    def _state(tokens):
        tokens = [token for row in tokens for token in row]
        return SimpleNamespace(hidden=torch.tensor(tokens)[:, None],
                               injected=torch.tensor(tokens)[:, None] + 100)

    def prelude(self, *, rows=None, batch=None):
        if batch is not None:
            self._prefill("pre", batch)
            return self._state([ts for ts, _ in batch])
        self._decode("pre", rows)
        return self._state([(row.token,) for row in rows])

    def core_prefill(self, batch, hidden, injected):
        self._prefill("recurrent", batch)
        self.test.assertTrue(torch.equal(hidden % 10, injected % 10))
        return SimpleNamespace(hidden=hidden + 10)

    def core_lanes(self, lanes, rows, hidden, injected):
        self._decode("recurrent", rows)
        self.test.assertTrue(torch.equal(hidden % 10, injected % 10))
        return SimpleNamespace(hidden=hidden + 10)

    def coda(self, hidden, *, rows=None, batch=None):
        if batch is not None:
            self._prefill("post", batch)
            tokens = [row[-1] for row, _ in batch]
        else:
            self._decode("post", rows)
            self.coda_decode.append([(row, int(h[0]) // 10) for row, h in zip(rows, hidden, strict=True)])
            tokens = [row.token for row in rows]
        return torch.nn.functional.one_hot(torch.tensor([(t + 1) % 10 for t in tokens]), 10).float()


@skipIf(torch is None, "Huginn routing requires PyTorch")
class HuginnTimelineTests(TestCase):
    def test_distinct_coda_depths_work_across_requests_and_reused_slots(self):
        from bench.recurrent.sglang_huginn import SGLangHuginnExecutor

        executor = object.__new__(SGLangHuginnExecutor)
        executor.device = torch.device("cpu")
        executor.depth, executor.capacity = 3, 32
        executor.free = list(range(executor.capacity - 1, -1, -1))
        executor.sequences, executor.request_depths = {}, {}
        executor.coda_group = dict(zip((1, 2, 3), (4, 5, 6), strict=True))
        executor._slot_ids = [x + 1 for x in range(7 * executor.capacity)]
        executor.bridge = _RecordingBridge(self)
        requests = [Request("a", (7, 3, 8), 7), Request("b", (7, 5), 5)]
        runtime = Runtime(executor, 2, 18)

        spec = runtime.run(requests, lambda r: GreedyPipeline(r, 3, (1,) if r.request_id == "a" else (2,)))
        ar = runtime.run(requests, lambda r: GreedyPipeline(r, 3))
        self.assertGreater(spec.mixed_forwards, 0)
        for r in requests:
            self.assertEqual(spec.requests[r.request_id].tokens, ar.requests[r.request_id].tokens)
        self.assertTrue(any(len({row.request_id for row, _ in call}) == 2 for call in executor.bridge.coda_decode))
        for call in executor.bridge.coda_decode:
            for row, depth in call:
                self.assertEqual({(s - 1) // executor.capacity for s in row.kv_path},
                                 {executor.coda_group[depth]})
        self.assertFalse(executor.sequences or executor.request_depths)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

    def test_historical_and_paper_depth_settings(self):
        request = Request("a", (3,), 16)
        self.assertEqual(policy_for("loopfill", 16, depth=HUGINN_DEPTH)(request).draft_depths, (4, 8))
        self.assertEqual(policy_for("loopspec_dual", 16, depth=HUGINN_DEPTH)(request).draft_depths, (8, 16))
        self.assertIsNone(policy_for("loopcache1", 8, depth=HUGINN_DEPTH)(request).margin)
