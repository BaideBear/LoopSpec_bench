"""Exercise Huginn's role routing without CUDA, with an explicit KV oracle."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import count
from types import SimpleNamespace
from unittest import TestCase, skipIf, skipUnless
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from bench.common import digest
from bench.recurrent.benchmark import HUGINN_DEPTH, arena_geometry, method_prefills, policy_for, run_arm
from bench.recurrent.copyloop import CopyLoop
from bench.recurrent.loopcache import LoopCacheDynamic
from bench.recurrent.loopspec import LoopSpec
from bench.recurrent.packloop import PackLoopEOQ
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Lane, Prefill, Request, Runtime
from bench.recurrent.sampling import PositionSampling
from bench.recurrent.wavefront import WaveFront
from test_recurrent_loopcache import NATIVE, load_dynamic_decoder
import test_recurrent_wavefront as native_wfd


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
    def executor(depth, capacity, coda_depths, bridge, *, share_prompt_kv=False):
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
        executor.audit = None
        executor._prompt_leases = {} if share_prompt_kv else None
        executor.reused_prompt_requests = 0 if share_prompt_kv else None
        return executor

    def test_physical_prefix_memo_is_per_request_and_timeline(self):
        executor = self.executor(4, 16, (1, 4), _RecordingBridge(self))
        executor._slot_ids = [3 + 2 * ((17 * i) % 64) for i in range(64)]
        prefixes = {}
        calls = []
        physical = executor._phys

        def counted(path):
            indices = tuple(path)
            calls.append(indices)
            return physical(indices)

        executor._phys = counted
        prefix_a, prefix_b = [1, 4, 8], [1, 4, 11]
        rows = [
            (Lane(("a", 0), None, 3, 9, 1), (prefix_a, (12,)), None),
            (Lane(("a", 1), ("a", 0), 4, 7, 1), (prefix_a, (12, 13)), None),
            (Lane(("a", 2), ("a", 0), 4, 4, 1), (prefix_a, (12, 14)), None),
            (Lane(("b", 0), None, 3, 9, 1), (prefix_b, (15,)), None),
            (Lane(("a", 0), None, 3, 9, 1), (prefix_a, (12,)), 0),
        ]
        for lane, (prefix, suffix), timeline in rows:
            offset = (lane.loop if timeline is None else timeline) * executor.capacity
            actual = executor._physical_row(lane, (prefix, suffix), prefixes, timeline=timeline)
            expected = tuple(executor._slot_ids[offset + slot] for slot in prefix + list(suffix))
            self.assertEqual((actual.request_id, actual.token, actual.position, actual.kv_path),
                             (lane.key[0], lane.token, lane.position, expected))
        self.assertEqual([path for path in calls if len(path) == 3], [(17, 20, 24), (17, 20, 27), (1, 4, 8)])
        prefix_a.append(12)
        lane = Lane(("a", 1), ("a", 0), 4, 7, 1)
        next_forward = executor._physical_row(lane, (prefix_a, (13,)), {})
        self.assertEqual(next_forward.kv_path, physical([17, 20, 24, 28, 29]))

    def test_prompt_aliases_are_read_only_and_alive_after_early_completion(self):
        class LeaseBridge(_RecordingBridge):
            prefilled = 0

            def prelude(self, *, rows=None, batch=None):
                if batch is not None:
                    self.prefilled += len(batch)
                    if self.prefilled == 1:
                        self.first_prompt = batch[0][1]
                    else:
                        for _, path in batch:
                            self.test.assertFalse(set(path).intersection(self.first_prompt))
                else:
                    writes = [row.kv_path[-1] for row in rows]
                    self.test.assertEqual(len(set(writes)), len(writes))
                    self.test.assertFalse(set(writes).intersection(self.first_prompt))
                return super().prelude(rows=rows, batch=batch)

        bridge = LeaseBridge(self)
        executor = self.executor(4, 32, (1, 4), bridge, share_prompt_kv=True)
        a = Request("a", (1, 2, 3), 1)
        b = Request("b", a.prompt, 8)
        late = Request("later", (7, 6), 4, arrival_tick=1)
        result = Runtime(executor, 2, 16).run(
            [a, b, late], lambda request: GreedyPipeline(request, 4, (1,)), continuous=True,
        )
        self.assertEqual(bridge.prefilled, 2)
        self.assertEqual(executor.reused_prompt_requests, 1)
        self.assertGreater(result.mixed_forwards, 0)
        self.assertEqual(result.requests["b"].tokens, tuple(range(4, 10)) + (0, 1))
        self.assertFalse(executor.sequences or executor.request_coda_groups or executor._prompt_leases)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

    def test_aliasing_requires_identical_coda_layout_and_proves_reuse_per_arm(self):
        requests = [Request(k, (1, 2, 3), 6) for k in "abcd"]
        rows, capacity = arena_geometry(
            [tuple(r.request_id for r in requests)], {r.request_id: (r.prompt, ()) for r in requests},
            batch=4, depth=4, draft=1, tokens=6, methods=("loopfill",), loopfill_nodes=16, share_prompt_kv=True,
        )
        executor = self.executor(4, capacity, (1, 2, 4), _RecordingBridge(self), share_prompt_kv=True)
        a, b, c, d = requests
        executor.prefill((Prefill(a, 4, (1,)), Prefill(b, 4, (1,)), Prefill(c, 4, (2,)),
                          Prefill(d, 4, (1,), share_readout_cache=True)))
        prefixes = {key: seq.prefix for key, seq in executor.sequences.items()}
        self.assertEqual(prefixes["a"], prefixes["b"])
        self.assertIsNot(prefixes["a"], prefixes["b"])
        for key in "cd":
            self.assertFalse(set(prefixes[key]).intersection(prefixes["a"]))
        for request in (b, a, d, c):
            executor.close(request.request_id)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

        runtime = Runtime(executor, 4, rows)
        for arm in ("ar", "loopfill"):
            result, diag = run_arm(runtime, requests, arm, 1, target_depth=4)
            self.assertEqual(result.max_forward_requests, 4)
            self.assertEqual(diag["reused_prompt_kv_requests"], 3)
            self.assertEqual({row.tokens for row in result.requests.values()}, {tuple(range(4, 10))})
            self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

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

    @skipUnless((native_wfd.UPSTREAM / "src/decoding/scheduler_batch.py").is_file(),
                "Requires the pinned WaveFront submodule")
    def test_wavefront_shared_coda_matches_native_after_rollback(self):
        depth, draft, budget = 6, 2, 24
        prompts = ((2, 3, 5), (7, 1, 8), (1, 1, 2))
        requests = [Request(str(i), prompt, budget) for i, prompt in enumerate(prompts)]
        policy = method_prefills(("wavefront",), draft, depth, budget)["wavefront"]
        self.assertEqual(policy.stored_readout_depths, (depth,))
        self.assertEqual(policy.draft_depths, (draft,))

        def predict(values):
            token = (len(values) + sum((i + 1) * (token + 3 * level)
                                       for i, (token, level) in enumerate(values))) % 10
            if values[-1][1] < depth:
                token = (token + len(values) % 2) % 10
            return token

        def logits(tokens):
            return torch.nn.functional.one_hot(torch.tensor(tokens), 10).float()

        class NativeCache(native_wfd.NativeOracleCache):
            def __init__(self, prompts):
                super().__init__(prompts)
                self.coda = [dict(enumerate((token, depth) for token in prompt)) for prompt in prompts]

            def drop_positions_at_and_after(self, idx, position):
                super().drop_positions_at_and_after(idx, position)
                self.coda[idx] = {p: value for p, value in self.coda[idx].items() if p < position}

        class Native(native_wfd.NativeOracleBlocks):
            def __init__(self):
                super().__init__()
                self.coda_trace = []

            def prefill(self, inputs):
                self.cache = NativeCache(inputs.tolist())
                return self.cache, logits([predict(tuple(row.values())) for row in self.cache.coda])

            def coda_argmax_union(self, ids, rows, cache):
                for idx, row in zip(ids, rows, strict=True):
                    cache.coda[idx][row.position] = (row.token_id, row.step)
                views = tuple((idx, row.position, tuple(cache.coda[idx][p] for p in range(row.position + 1)))
                              for idx, row in zip(ids, rows, strict=True))
                self.coda_trace.append(views)
                return [predict(values) for _, _, values in views]

        class Bridge(_RecordingBridge):
            def __init__(self, test):
                super().__init__(test)
                self.cache = {}
                self.coda_trace = []
                self.prefill_levels = []

            def coda(self, hidden, *, rows=None, batch=None):
                if batch is not None:
                    predictions, begin = [], 0
                    for tokens, slots in batch:
                        level = int(hidden[begin, 0]) // 10
                        self.prefill_levels.append(level)
                        values = tuple((token, level) for token in tokens)
                        self.cache.update(zip(slots, values, strict=True))
                        predictions.append(predict(values))
                        begin += len(tokens)
                    return logits(predictions)
                for row, h in zip(rows, hidden, strict=True):
                    self.cache[row.kv_path[-1]] = (row.token, int(h[0]) // 10)
                views = tuple((int(row.request_id), row.position, tuple(self.cache[s] for s in row.kv_path))
                              for row in rows)
                self.coda_trace.append(views)
                return logits([predict(values) for _, _, values in views])

        native = Native()
        official = native_wfd.native_scheduler()(
            native, torch.tensor(prompts), budget, SimpleNamespace(T_total=depth, T_draft=draft), emus=None,
        )
        bridge = Bridge(self)
        executor = self.executor(depth, 256, (depth,), bridge)
        policies = {req.request_id: WaveFront(req, depth, draft) for req in requests}
        actual = Runtime(executor, len(requests), 48).run(requests, lambda r: policies[r.request_id])
        self.assertEqual(bridge.prefill_levels, [depth] * len(requests))
        self.assertEqual(bridge.coda_trace, native.coda_trace)
        self.assertEqual(actual.max_forward_requests, len(requests))
        self.assertGreater(sum(policy.acceptances for policy in policies.values()), 0)
        self.assertGreater(sum(policy.rejections for policy in policies.values()), 0)
        for req, reference in zip(requests, official.per_seq, strict=True):
            policy = policies[req.request_id]
            self.assertEqual(actual.requests[req.request_id].tokens, tuple(reference.tokens))
            self.assertEqual((policy.acceptances, policy.rejections),
                             (reference.n_drafts_accepted, reference.n_rollback_events))
        self.assertFalse(executor.sequences or executor.request_coda_groups)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

    def test_loopspec_and_copyloop_route_depth_sensitive_coda_in_a_mixed_batch(self):
        class DepthBridge(_RecordingBridge):
            def coda(self, hidden, *, rows=None, batch=None):
                super().coda(hidden, rows=rows, batch=batch)
                if batch is not None:
                    last = torch.tensor([len(tokens) for tokens, _ in batch]).cumsum(0) - 1
                    hidden = hidden.index_select(0, last)
                values = hidden.flatten()
                tokens = (2 * (values % 10) + values // 10) % 10
                return torch.nn.functional.one_hot(tokens, 10).float()

        depth = 8
        requests = [Request("a", (7, 3, 8), 19), Request("b", (6, 1), 15)]
        for make_policy, drafts in (
            (lambda r: LoopSpec(r, depth, 2), (2,)),
            (lambda r: LoopSpec(r, depth, 1, 2), (1, 2)),
            (lambda r: CopyLoop(r, depth, 1), (1,)),
            (lambda r: CopyLoop(r, depth, 1, 2), (1, 2)),
        ):
            executor = self.executor(depth, 256, (1, 2, depth), DepthBridge(self))
            runtime = Runtime(executor, len(requests), 512)
            with patch.object(executor, "retain", wraps=executor.retain) as retained:
                spec = runtime.run(requests, make_policy)
            trace = executor.bridge.coda_decode.copy()
            ar = runtime.run(requests, lambda r: GreedyPipeline(r, depth))
            self.assertEqual(spec.max_forward_requests, 2)
            self.assertGreater(spec.mixed_forwards, 0)
            self.assertEqual({level for call in trace for _, level in call}, {*drafts, depth})
            self.assertTrue(any(len({level for _, level in call}) > 1 for call in trace))
            self.assertTrue(any(c.args[0].discarded for c in retained.call_args_list))
            for r in requests:
                self.assertEqual(spec.requests[r.request_id].tokens, ar.requests[r.request_id].tokens)
            for call in trace:
                for row, level in call:
                    self.assertEqual({(slot - 1) // executor.capacity for slot in row.kv_path},
                                     {executor.coda_group[level]})
            self.assertFalse(executor.sequences or executor.request_coda_groups)
            self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

    def test_huginn_depth_four_dual_draft_rolls_back_coda_with_real_batch_geometry(self):
        def target(prefix):
            return (sum((i + 1) * t for i, t in enumerate(prefix)) + 2 * len(prefix)) % 10

        def predict(values):
            depth = values[-1][1]
            offset = {4: int(len(values) % 3 != 0), 8: 2 * int(len(values) % 3 != 1), 32: 0}[depth]
            return (target([token for token, _ in values]) + offset) % 10

        def logits(values):
            return torch.nn.functional.one_hot(torch.tensor(values), 10).float()

        class CausalBridge(_RecordingBridge):
            def __init__(self, test):
                super().__init__(test)
                self.cache = {}
                self.misses = set()
                self.peak_lanes_per_request = 0

            def core_lanes(self, lanes, rows, hidden, injected):
                widths = Counter(lane.key[0] for lane in lanes)
                self.peak_lanes_per_request = max(self.peak_lanes_per_request, max(widths.values()))
                return super().core_lanes(lanes, rows, hidden, injected)

            def coda(self, hidden, *, rows=None, batch=None):
                super().coda(hidden, rows=rows, batch=batch)
                if batch is not None:
                    predictions, begin = [], 0
                    for tokens, slots in batch:
                        depth = int(hidden[begin, 0]) // 10
                        values = tuple((token, depth) for token in tokens)
                        self.cache.update(zip(slots, values, strict=True))
                        predictions.append(predict(values))
                        begin += len(tokens)
                    return logits(predictions)
                for row, state in zip(rows, hidden, strict=True):
                    self.cache[row.kv_path[-1]] = (row.token, int(state[0]) // 10)
                predictions = []
                for row in rows:
                    values = [self.cache[slot] for slot in row.kv_path]
                    self.test.assertEqual({d for _, d in values}, {values[-1][1]})
                    prediction = predict(values)
                    if prediction != target([t for t, _ in values]):
                        self.misses.add(values[-1][1])
                    predictions.append(prediction)
                return logits(predictions)

        depth, draft, budget = HUGINN_DEPTH, 4, 32
        requests = [Request(str(i), prompt, budget) for i, prompt in enumerate(
            ((7, 3, 8), (6, 1), (1, 1, 9, 7, 2), (9, 3, 3, 0, 6, 4, 5))
        )]
        records = {r.request_id: (r.prompt, ()) for r in requests}
        rows, capacity = arena_geometry([tuple(records)], records, batch=len(requests), depth=depth,
                                        draft=draft, tokens=budget, methods=("loopspec_dual",), loopfill_nodes=16)
        self.assertEqual(rows, len(requests) * 54)
        bridge = CausalBridge(self)
        executor = self.executor(depth, capacity, (4, 8, depth), bridge)
        policy = policy_for("loopspec_dual", draft, depth=depth)
        with patch.object(executor, "retain", wraps=executor.retain) as retained:
            result = Runtime(executor, len(requests), rows).run(requests, policy)
        self.assertEqual(result.max_forward_requests, len(requests))
        self.assertEqual(bridge.peak_lanes_per_request, 54)
        self.assertTrue(any(c.args[0].discarded for c in retained.call_args_list))
        self.assertEqual(bridge.misses, {4, 8})
        self.assertTrue(any({4, 8, depth} <= {d for _, d in call} for call in bridge.coda_decode))
        for request in requests:
            independent = list(request.prompt)
            for _ in range(budget):
                independent.append(target(independent))
            self.assertEqual(result.requests[request.request_id].tokens, tuple(independent[len(request.prompt):]))
        self.assertFalse(executor.sequences or executor.request_coda_groups)
        self.assertEqual(sorted(executor.free), list(range(capacity)))

    def test_matrix_tree_and_packed_methods_share_one_arena_with_slot_reuse(self):
        depth, draft = HUGINN_DEPTH, 8
        family_size = 8

        def next_token(prefix):
            last = prefix[-1]
            offset = 1 + int(len(prefix) % 5 == 0 and sum(prefix) % 7 < 2)
            return last // family_size * family_size + (last + offset) % family_size

        class Bridge(_RecordingBridge):
            @staticmethod
            def _state(tokens):
                # The base bridge encodes depth in units of ten.
                return _RecordingBridge._state([tuple(t % 10 for t in ts) for ts in tokens])

            def _decode(self, role, rows):
                super()._decode(role, rows)
                for row in rows:
                    prefix = tuple(self.written[role, slot][1] for slot in row.kv_path)
                    self.test.assertEqual(prefix[-1], row.token)
                    self.test.assertEqual({token // family_size for token in prefix}, {int(row.request_id)})

            def logits(self, prefixes, levels):
                rows = torch.full((len(prefixes), 4 * family_size), -10.)
                for i, (prefix, level) in enumerate(zip(prefixes, levels, strict=True)):
                    target = next_token(prefix)
                    # Draft/copy candidates can be wrong even when a different
                    # request in the same forward has a correct candidate.
                    miss = level < depth and (sum(prefix) + len(prefix) + level) % 3 != 0
                    base = target // family_size * family_size
                    token = base + (target + miss) % family_size
                    rows[i, base:base + family_size] = 0.
                    rows[i, token] = 8.
                    rows[i, target] = 4. if miss else 8.
                return rows

            def coda(self, hidden, *, rows=None, batch=None):
                if batch is not None:
                    self._prefill("post", batch)
                    levels, offset = [], 0
                    for tokens, _ in batch:
                        levels.append(int(hidden[offset, 0]) // 10)
                        offset += len(tokens)
                    return self.logits([tokens for tokens, _ in batch], levels)
                self._decode("post", rows)
                levels = [int(h[0]) // 10 for h in hidden]
                self.coda_decode.append(list(zip(rows, levels, strict=True)))
                return self.logits([tuple(self.written["post", slot][1] for slot in row.kv_path)
                                    for row in rows], levels)

        prompts = tuple(tuple(i * family_size + j % family_size for j in range(length))
                        for i, length in enumerate((13, 7, 17, 9)))
        requests, expected = [], {}
        for i, (prompt, budget) in enumerate(zip(prompts, (23, 15, 31, 19), strict=True)):
            prefix = list(prompt)
            for _ in range(budget):
                prefix.append(next_token(prefix))
            output = tuple(prefix[len(prompt):])
            eos = frozenset({output[2]}) if i == 1 else frozenset()
            if eos:
                output = output[:output.index(next(iter(eos))) + 1]
            requests.append(Request(str(i), prompt, budget, eos))
            expected[str(i)] = output, "eos" if eos else "length"

        labels = ("ar", "wavefront", "loopspec", "loopspec_dual", "copyloop", "loopcache1", "loopfill",
                  "packloop_adaptive_packed", "packloop_adaptive_split")
        records = {request.request_id: (request.prompt, expected[request.request_id][0]) for request in requests}
        rows, capacity = arena_geometry([tuple(records)], records, batch=len(requests), depth=depth,
                                        draft=draft, tokens=31, methods=labels, loopfill_nodes=16)
        bridge = Bridge(self)
        executor = self.executor(depth, capacity, (4, 8, 16, depth), bridge)
        # Do not clear the bridge's physical slots between methods. Only the
        # arena changes slot ownership, like on the real ModelRunner.
        traces = {}
        for method in labels:
            with self.subTest(method=method), patch.object(executor, "retain", wraps=executor.retain) as retain:
                runtime = Runtime(executor, len(requests), rows, clock=count().__next__)
                if method.startswith("packloop_adaptive_"):
                    controller = PackLoopEOQ(
                        depth, draft, lambda contexts, width: (1, 2), narrow_at=4,
                        packed=method.endswith("_packed"), screen_all=False,
                    )
                    result = runtime.run(requests, controller.make_policy, batch_policy=controller)
                else:
                    result = runtime.run(requests, policy_for(method, draft, depth=depth))
                self.assertEqual({rid: (r.tokens, r.stop) for rid, r in result.requests.items()}, expected)
                self.assertEqual(result.max_forward_requests, len(requests))
                self.assertTrue(result.mixed_forwards)
                self.assertFalse(executor.sequences or executor.request_coda_groups)
                self.assertEqual(sorted(executor.free), list(range(capacity)))
                traces[method] = [(tuple(call.args[0].verified), frozenset(call.args[0].discarded))
                                  for call in retain.call_args_list]
        for method in ("loopfill", "loopspec_dual", "packloop_adaptive_packed"):
            self.assertTrue(any(discarded for _, discarded in traces[method]), method)
        self.assertEqual(traces["packloop_adaptive_packed"], traces["packloop_adaptive_split"])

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

        sampled = [replace(r, sampling=PositionSampling(0.7, 123, r.request_id)) for r in requests]
        result, diagnostics = run_arm(Runtime(executor, 2, 18), sampled, "ar", 1,
                                      target_depth=4, prefill_chunk_tokens=3)
        for r in sampled:
            expected = result.requests[r.request_id].tokens
            events = [e for e in diagnostics["target_logit_audit"] if e["request_id"] == r.request_id]
            self.assertEqual(len(events), r.max_new_tokens)
            for i, (event, token) in enumerate(zip(events, expected, strict=True)):
                sample = event["sample"]
                self.assertEqual(event["prefix_sha256"], digest((*r.prompt, *expected[:i])))
                self.assertEqual((sample["token"], sample["uniform"]), (token, r.sampling.draw(i).uniform))
                self.assertLessEqual(sample["lower_mass"], sample["target_mass"])
                self.assertLess(sample["target_mass"], sample["upper_mass"])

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
