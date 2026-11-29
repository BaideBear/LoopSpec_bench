"""Exercise Huginn's role routing without CUDA, with an explicit KV oracle."""
from collections import defaultdict
from types import SimpleNamespace
from unittest import TestCase, skipIf, skipUnless

try:
    import torch
except ImportError:
    torch = None

from bench.recurrent.benchmark import HUGINN_DEPTH, policy_for
from bench.recurrent.loopcache import LoopCacheDynamic
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_loopcache import NATIVE, load_dynamic_decoder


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
    @staticmethod
    def executor(depth, capacity, coda_depths, bridge):
        from bench.recurrent.sglang_huginn import SGLangHuginnExecutor

        executor = object.__new__(SGLangHuginnExecutor)
        executor.device = torch.device("cpu")
        executor.depth, executor.capacity = depth, capacity
        executor.free = list(range(executor.capacity - 1, -1, -1))
        executor.sequences, executor.request_coda_groups = {}, {}
        executor._partial_prefills = {}
        executor.coda_group = {d: i for i, d in enumerate(coda_depths)}
        executor._slot_ids = list(range(1, depth * capacity + 1))
        executor.bridge = bridge
        executor.pass_timer = None
        return executor

    def test_distinct_coda_depths_work_across_requests_and_reused_slots(self):
        executor = self.executor(3, 32, (1, 2, 3), _RecordingBridge(self))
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
        self.assertFalse(executor.sequences or executor.request_coda_groups)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))
        written = executor.bridge.written
        self.assertTrue(any(("recurrent", slot) in written and ("post", slot) in written
                            for role, slot in written if role == "pre"))

    def test_chunked_prefill_preserves_role_prefixes_and_only_final_logits(self):
        from bench.recurrent.sglang_huginn import TargetLogitAudit

        class ChunkBridge(_RecordingBridge):
            @staticmethod
            def _stage_extend(rows):
                return rows

            def _chunk(self, role, rows):
                for row in rows:
                    for i, slot in enumerate(row.prefix):
                        self.test.assertEqual(self.written[role, slot][0], i)
                    for i, (token, slot) in enumerate(zip(row.tokens, row.writes, strict=True), len(row.prefix)):
                        self.written[role, slot] = (i, token)

            def prelude(self, *, rows=None, batch=None):
                if batch is None:
                    return super().prelude(rows=rows)
                self._chunk("pre", batch)
                return self._state([row.tokens for row in batch])

            def core_prefill(self, batch, hidden, injected):
                self._chunk("recurrent", batch)
                return SimpleNamespace(hidden=hidden + 10)

            def coda(self, hidden, *, rows=None, batch=None):
                if batch is None:
                    return super().coda(hidden, rows=rows)
                self._chunk("post", batch)
                return torch.nn.functional.one_hot(torch.tensor([(row.tokens[-1] + 1) % 10 for row in batch]), 10).float()

        executor = self.executor(4, 64, (1, 2, 4), ChunkBridge(self))
        executor.audit = TargetLogitAudit()
        executor.audit.begin()
        requests = [Request("a", (1, 3), 5), Request("b", (7, 5, 3, 2, 8, 6, 4), 4)]
        result = Runtime(executor, 2, 18).run(requests, lambda r: GreedyPipeline(r, 4, (1, 2)),
                                             prefill_chunk_tokens=3)
        self.assertEqual((result.prefill_steps, result.interleaved_prefill_steps), (3, 2))
        for r in requests:
            expected = tuple((r.prompt[-1] + i + 1) % 10 for i in range(r.max_new_tokens))
            self.assertEqual(result.requests[r.request_id].tokens, expected)
            events = [e for e in executor.audit.events if e["request_id"] == r.request_id]
            self.assertTrue(all(e["prefix_tokens"] >= len(r.prompt) for e in events))
        self.assertFalse(executor._partial_prefills or executor.sequences or executor.request_coda_groups)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

    @skipUnless((NATIVE / "dynamic.py").is_file(), "Requires the pinned LoopCache submodule")
    def test_m1_shared_coda_matches_native_position_cache_each_cycle(self):
        decoder = load_dynamic_decoder()
        depth, shallow = 6, 2
        # Native uses one budget per batch; EOS exercises uneven completion.
        eos = frozenset({8})
        a = Request("a", (7, 3, 8), 14, eos)
        b = Request("b", (6, 5), 14, eos)
        local = Request("local", (4, 1), 10)

        def logits(values):
            token, level = values[-1]
            signature = sum((i + 1) * (t + 11 * d) for i, (t, d) in enumerate(values))
            target = (token * 2 + len(values)) % 10
            best = target if level == depth else (target + 1 + signature % 3) % 10
            out = torch.arange(10).float() * (signature + 1) * 0.00001
            out[best] += 10
            return out

        class Bridge(_RecordingBridge):
            def __init__(self, test):
                super().__init__(test)
                self.cache = {}
                self.writes = defaultdict(list)
                self.prefills = defaultdict(list)
                self.trace = defaultdict(list)

            def coda(self, hidden, *, rows=None, batch=None):
                if batch is not None:
                    outputs, offset = [], 0
                    for tokens, slots in batch:
                        level = int(hidden[offset, 0]) // 10
                        offset += len(tokens)
                        self.prefills[tokens].append(level)
                        values = tuple((t, level) for t in tokens)
                        self.cache.update(zip(slots, values, strict=True))
                        outputs.append(logits(values))
                    return torch.stack(outputs)
                self.coda_decode.append([(row, int(h[0]) // 10) for row, h in zip(rows, hidden, strict=True)])
                for row, h in zip(rows, hidden, strict=True):
                    slot = row.kv_path[-1]
                    self.cache[slot] = (row.token, int(h[0]) // 10)
                    self.writes[slot].append((row.request_id, row.position, row.token))
                outputs, records = [], defaultdict(list)
                for row in rows:
                    values = tuple(self.cache[slot] for slot in row.kv_path)
                    records[row.request_id].append((row.position, values))
                    outputs.append(logits(values))
                for request, entries in records.items():
                    self.trace[request].append(entries)
                return torch.stack(outputs)

        class Native:
            family, device, dtype = "huginn", torch.device("cpu"), torch.float32
            batch_size, total_depth, config = 2, depth, SimpleNamespace(hidden_size=2)
            state_bank = [torch.zeros(50, 2)]
            model = SimpleNamespace(lm_head=lambda x: x)

            def __init__(self):
                self.caches = [[(token, depth) for token in r.prompt] + [None] * 30 for r in (a, b)]
                self.trace = [[], []]

            def initialize_rows(self, tokens, positions, cache, valid):
                return None, torch.stack((tokens, tokens * 0), dim=-1).float()

            def advance_rows(self, hidden, injected, positions, depths, cache, valid):
                return torch.stack((injected[..., 0], depths + 1), dim=-1)

            def finish_rows(self, state, positions, cache, valid):
                result = torch.zeros((*valid.shape, 10))
                for i, row in enumerate(self.caches):
                    due = [(int(index), int(positions[i, index])) for index in valid[i].nonzero().flatten()]
                    for index, position in due:
                        row[position] = tuple(state[i, index].int().tolist())
                    entries = []
                    for index, position in due:
                        values = tuple(row[:position + 1])
                        entries.append((position, values))
                        result[i, index] = logits(values)
                    if entries:
                        self.trace[i].append(entries)
                return result

        native = Native()
        prepared = SimpleNamespace(cache=SimpleNamespace(capacity=40),
                                   lengths=torch.tensor([len(r.prompt) for r in (a, b)]),
                                   logits=torch.stack([logits(tuple(row[:len(r.prompt)]))
                                                       for row, r in zip(native.caches, (a, b), strict=True)]))
        official = decoder(native, prepared, a.max_new_tokens,
                           {"draft_depth": shallow, "policy": "always"}, tuple(eos))
        for _ in range(a.max_new_tokens * depth):
            if official.finished.all():
                break
            official.cycle()
        self.assertTrue(official.finished.all())

        bridge = Bridge(self)
        executor = self.executor(depth, 64, (shallow, depth), bridge)
        m1 = {r.request_id: LoopCacheDynamic(r, depth, shallow, margin=None) for r in (a, b)}
        strategies = dict(m1)
        strategies[local.request_id] = GreedyPipeline(local, depth, (shallow,))
        report = Runtime(executor, 3, 15).run([a, b, local], lambda r: strategies[r.request_id])
        self.assertGreater(report.mixed_forwards, 0)
        for i, r in enumerate((a, b)):
            self.assertEqual(bridge.prefills[r.prompt], [depth])
            self.assertEqual(bridge.trace[r.request_id], native.trace[i])
            self.assertEqual(report.requests[r.request_id].tokens,
                             tuple(official.output[i, :official.count[i]].tolist()))
        self.assertEqual(bridge.prefills[local.prompt], [shallow, depth])
        self.assertLess(len(report.requests["b"].tokens), len(report.requests["a"].tokens))
        self.assertGreater(sum(p.target_replacements + p.dynamic_replacements for p in m1.values()), 0)
        self.assertTrue(any(len(entries) > 1 for entries in bridge.trace["a"] + bridge.trace["b"]))
        self.assertTrue(any(any(a[:2] == b[:2] and a[2] != b[2] for a, b in zip(history, history[1:]))
                            for history in bridge.writes.values()))
        for call in bridge.coda_decode:
            for row, level in call:
                group = executor.coda_group[level if row.request_id == local.request_id else depth]
                self.assertTrue(all((slot - 1) // executor.capacity == group for slot in row.kv_path))
        self.assertFalse(executor.sequences or executor.request_coda_groups)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

    def test_historical_and_paper_depth_settings(self):
        request = Request("a", (3,), 16)
        self.assertEqual(policy_for("loopfill", 16, depth=HUGINN_DEPTH)(request).draft_depths, (4, 8))
        self.assertEqual(policy_for("loopspec_dual", 16, depth=HUGINN_DEPTH)(request).draft_depths, (8, 16))
        self.assertIsNone(policy_for("loopcache1", 8, depth=HUGINN_DEPTH)(request).margin)
