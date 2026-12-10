import os
import sys
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from bench.recurrent.loopcache_cyclic import CyclicPass, CyclicRow, core_views
from test_recurrent_loopcache import torch


@skipUnless(torch is not None, "Requires PyTorch")
class IndexedCyclicTests(TestCase):
    def test_m3_routes_old_private_loop_then_drops_it_on_slot_reuse(self):
        from bench.recurrent.sglang_loopcache import _CyclicBatch, _State

        slots = list(range(1, 201))
        role_layers = {"pre": (), "recurrent": (SimpleNamespace(layer_id=0),), "post": ()}
        arena = SimpleNamespace(model=SimpleNamespace(attention_layers=role_layers), bridge=None,
                                capacity=50, depth=4, _phys=lambda ids: tuple(slots[i] for i in ids),
                                sequences={"a": SimpleNamespace(prefix=[0, 1, 2])}, free=[])
        batch = _CyclicBatch(arena, ((1, 1),))
        a, b, old, d, new = (("a", i) for i in range(5))
        rows = (
            CyclicRow(a, None, 3, 6, "trusted", 1, False, None, None),
            CyclicRow(b, a, 4, 7, "trusted", 1, False, None, None),
            CyclicRow(b, a, 4, 7, "spec", 3, False, None, None),
            CyclicRow(d, old, 6, 8, "spec", 3, False, None, None),
        )
        batch.nodes = {a: _State(3), b: _State(4, private_slot=7, private_loops={3}),
                       old: _State(5, private_slot=8, private_loops={3}),
                       d: _State(6, private_slot=9, private_loops={3})}

        def path(route):
            group = next(g for g in route.groups if 3 in g.rows)
            mask = group.tail_mask[group.rows.index(3)]
            return group.prefix + tuple(slot for slot, live in zip(group.tail, mask, strict=True) if live)

        before = CyclicPass(1, 4, 3, rows, (a, b, old, d))
        # timeline 3 for the shared prefix and private tail, timeline 1 for
        # fallback from the current trusted branch.
        self.assertEqual(path(batch._route((before,), rows, {}, gate=(1, 1))),
                         (151, 152, 153, 54, 158, 159, 160))
        stale = batch._release(old)
        self.assertEqual(arena.free, [8])
        batch.nodes[new] = _State(stale.slot, private_slot=arena.free.pop(), private_loops={2})
        # The new node at the same position has not executed loop 3. KV bytes
        # from the old node still occupy physical slot 159 but must be invisible.
        after_rows = (*rows[:-1], CyclicRow(d, new, 6, 8, "spec", 3, False, None, None))
        after = CyclicPass(1, 4, 3, after_rows, (a, b, new, d))
        self.assertEqual(path(batch._route((after,), after_rows, {}, gate=(1, 1))),
                         (151, 152, 153, 54, 158, 160))

    def test_phase_driver_batches_requests_and_returns_all_slots(self):
        from bench.recurrent.runtime import Readout, Request
        from bench.recurrent.sglang_loopcache import run_cyclic_sglang

        def gold(token, position):
            return token // 32 * 32 + (token * 3 + position + 1) % 29

        class Worker:
            capacity, depth = 96, 4
            prelude_timeline = 0

            def __init__(self, huginn):
                self.huginn = huginn
                self.free = list(range(self.capacity - 1, -1, -1))
                self.bridge = self
                self.row_ids = torch.arange(24)
                self.sequences = {}
                self.coda_group = {4: 0}
                self.tags = {}
                self.reused = False
                self.mixed = False
                self.routed_layers = False
                self.model = SimpleNamespace(
                    attention_layers={"pre": (SimpleNamespace(layer_id=0),) if huginn else (),
                                      "recurrent": (SimpleNamespace(layer_id=1), SimpleNamespace(layer_id=2)),
                                      "post": (SimpleNamespace(layer_id=3),) if huginn else ()},
                    pre_executor=SimpleNamespace(embed_tokens=lambda ids: torch.stack((ids, ids * 0), dim=-1)),
                )

            def _allocate(self, n):
                return [self.free.pop() for _ in range(n)]

            def _phys(self, logical):
                return tuple(i + 1 for i in logical)

            def _indices(self, values):
                return torch.tensor(values, dtype=torch.long)

            def close(self, request_id):
                seq = self.sequences.pop(request_id, None)
                if seq is not None:
                    self.free.extend(seq.prefix)

            def prefill(self, batch):
                out = {}
                for item in batch:
                    req = item.request
                    prefix = self._allocate(len(req.prompt))
                    self.sequences[req.request_id] = SimpleNamespace(prefix=prefix)
                    timelines = [(1, d) for d in range(4)] + [(2, d) for d in range(4)]
                    if self.huginn:
                        timelines += [(0, self.prelude_timeline), (3, self.coda_group[self.depth])]
                    for layer, timeline in timelines:
                        for pos, (slot, token) in enumerate(zip(prefix, req.prompt, strict=True)):
                            self.tags[layer, 1 + timeline * self.capacity + slot] = token, pos
                    out[req.request_id] = Readout(gold(req.prompt[-1], len(req.prompt) - 1))
                return out

            def _write(self, layer, slot, token, pos):
                old = self.tags.get((layer, slot))
                if old is not None and old != (token, pos):
                    self.reused = True
                self.tags[layer, slot] = token, pos

            def prelude(self, *, rows):
                tokens = torch.tensor([row.token for row in rows])
                for row in rows:
                    self._write(0, row.kv_path[-1], row.token, row.position)
                    test.assertEqual([self.tags[0, slot][1] for slot in row.kv_path],
                                     list(range(row.position + 1)))
                return SimpleNamespace(hidden=torch.stack((tokens, tokens * 0), 1), injected=tokens[:, None])

            def cyclic_role(self, role, tokens, positions, layers, hidden, injected=None):
                test.assertEqual(tokens, hidden[:, 0].tolist())
                if role == "recurrent":
                    self.mixed |= len({token // 32 for token in tokens}) > 1
                    self.routed_layers |= len({id(route) for route in layers.values()}) > 1
                    if self.huginn:
                        test.assertTrue(torch.equal(injected[:, 0], hidden[:, 0]))
                for layer, route in layers.items():
                    for slot, token, pos in zip(route.writes, tokens, positions, strict=True):
                        self._write(layer, slot, token, pos)
                    for group in route.groups:
                        for row, mask in zip(group.rows, group.tail_mask, strict=True):
                            path = group.prefix + tuple(s for s, on in zip(group.tail, mask, strict=True) if on)
                            values = [self.tags[layer, s] for s in path]
                            test.assertEqual(values[-1], (tokens[row], positions[row]))
                            test.assertEqual({token // 32 for token, _ in values}, {tokens[row] // 32})
                            test.assertEqual([p for _, p in values], sorted({p for _, p in values}))
                if role == "recurrent":
                    return SimpleNamespace(hidden=hidden + hidden.new_tensor([0, 1]))
                logits = torch.zeros(len(tokens), 64)
                for i, (token, pos, age) in enumerate(zip(tokens, positions, hidden[:, 1].tolist(), strict=True)):
                    pick = gold(token, pos)
                    if age < self.depth and (pos + age) % 3:
                        pick = token // 32 * 32 + (pick + 1) % 29
                    logits[i, pick] = 2.
                return SimpleNamespace(next_token_logits=logits)

        test = self
        requests = (Request("left", (2, 3), 31), Request("right", (34, 35, 36, 37, 38), 19))
        for huginn in (False, True):
            for gates in ((), ((1, 1),)):
                with self.subTest(huginn=huginn, gates=gates):
                    worker = Worker(huginn)
                    result = run_cyclic_sglang(worker, requests, draft_depth=1, width=5, interval=1,
                                               policy="spec", margin=.125, work_penalty=0., draft_gates=gates)
                    for req in requests:
                        output, token = [], req.prompt[-1]
                        for pos in range(len(req.prompt) - 1, len(req.prompt) - 1 + req.max_new_tokens):
                            token = gold(token, pos)
                            output.append(token)
                        self.assertEqual(result.requests[req.request_id].tokens, tuple(output))
                    self.assertEqual(result.max_forward_requests, 2)
                    self.assertGreater(result.mixed_forwards, 0)
                    self.assertTrue(worker.mixed)
                    self.assertTrue(worker.reused)
                    self.assertEqual(worker.routed_layers, bool(gates))
                    self.assertGreater(sum(r.loop_rows for r in result.requests.values()), result.forwards * 2)
                    self.assertFalse(worker.sequences)
                    self.assertEqual(sorted(worker.free), list(range(worker.capacity)))

        from unittest.mock import patch

        worker = Worker(True)
        execute = worker.cyclic_role
        saw_private = False

        def fail_post(role, tokens, positions, layers, *args):
            nonlocal saw_private
            if role == "recurrent" and len(layers) == 2:
                route_a, route_b = layers.values()
                # A differing write means the phase has both private and
                # ordinary scratch destinations for a speculative row.
                saw_private |= route_a.writes != route_b.writes
            if role == "post" and saw_private:
                raise RuntimeError("post failed")
            return execute(role, tokens, positions, layers, *args)

        with patch.object(worker, "cyclic_role", side_effect=fail_post), self.assertRaisesRegex(RuntimeError, "post failed"):
            run_cyclic_sglang(worker, requests, draft_depth=1, width=5, interval=1,
                              policy="spec", margin=.125, work_penalty=0., draft_gates=((1, 1),))
        self.assertTrue(saw_private)
        self.assertFalse(worker.sequences)
        self.assertEqual(sorted(worker.free), list(range(worker.capacity)))
        self.assertEqual(run_cyclic_sglang(worker, requests, draft_depth=1, width=5, interval=1,
                                          policy="spec", margin=.125, work_penalty=0.,
                                          draft_gates=((1, 1),)).max_forward_requests, 2)

    def test_multirequest_routing_matches_independent_dense_attention(self):
        from bench.recurrent.sglang_cyclic import (
            CyclicTritonAttention, IndexedLayer, lower_cyclic_layer, stage_indexed_layer,
        )

        plans = []
        for request, base in (("a", 3), ("b", 5)):
            keys = tuple((request, i) for i in range(4))
            rows = tuple(CyclicRow(keys[i], keys[i - 1] if i else None, base + i, 10 + i,
                                   branch, loop, False, None, None)
                         for i, branch, loop in ((0, "trusted", 1), (1, "trusted", 1),
                                                  (1, "spec", 3), (3, "spec", 1)))
            plans.append(CyclicPass(1, 4, base, rows, keys))
        # Native model rows are interleaved across requests; grouped attention
        # must restore their order before handing results back to the model.
        queries = tuple(row for pair in zip(*(p.rows for p in plans), strict=True) for row in pair)
        order = {row.id: i for i, row in enumerate(queries)}
        rng = torch.Generator().manual_seed(542)
        q, k, v = [torch.randn(len(queries), 2, 4, generator=rng) for _ in range(3)]

        class Pool:
            def __init__(self):
                self.keys = torch.randn(164, 2, 4, generator=rng)
                self.values = torch.randn(164, 2, 4, generator=rng)
                self.calls = []

            def set_kv_buffer(self, layer, slots, k, v):
                self.keys[slots], self.values[slots] = k, v
                self.calls.append(layer.layer_id)

            def get_kv_buffer(self, layer_id):
                self.calls.append(layer_id)
                return self.keys, self.values

        def attention(q, out, keys, values, ks, vs, qo, kv, indices, prefix, max_q, *,
                      custom_mask, mask_indptr, sm_scale, logit_cap, is_causal):
            self.assertFalse(is_causal)
            self.assertEqual((ks, vs, logit_cap), (1., 1., 0.))
            for a, b, c, d, m, n in zip(qo[:-1], qo[1:], kv[:-1], kv[1:],
                                       mask_indptr[:-1], mask_indptr[1:], strict=True):
                mask = custom_mask[m:n].reshape(b - a, d - c)
                keys_for_group = keys[indices[c:d]]
                values_for_group = values[indices[c:d]]
                scores = torch.einsum("qhd,khd->qhk", q[a:b], keys_for_group) * sm_scale
                scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
                out[a:b] = torch.einsum("qhk,khd->qhd", scores.softmax(-1), values_for_group)

        for layer_id, gate in ((0, None), (1, (1, 1))):
            writes, groups, reference = [None] * len(queries), [], {}
            for request_index, plan in enumerate(plans):
                offset = request_index * 80

                def prefix_slots(loop, extent):
                    return tuple(offset + 1 + loop * 12 + i for i in range(extent))

                private = ({(plan.lineage[1], 3): offset + 55, (plan.lineage[3], 1): offset + 56}
                           if gate else {})
                # A discarded node at the same position still has bytes in the
                # pool, but its old key is not in the new lineage.
                private[(plan.lineage[0][0], 99), 3] = offset + 57
                views = core_views(plan, gate=gate, cached_draft=private)
                current = {}
                for i, row in enumerate(plan.rows):
                    view = views[row.id]
                    slot = (prefix_slots(plan.phase, row.position + 1)[-1] if view.write_prefix else
                            private[row.key, row.loop] if view.write_private else offset + 60 + i)
                    current[row.id] = writes[order[row.id]] = slot
                groups.extend(lower_cyclic_layer(plan, views, order, prefix_slots=prefix_slots,
                                                 scratch_slots=current, private_slots=private))
                for row in plan.rows:
                    view = views[row.id]
                    reference[order[row.id]] = prefix_slots(view.prefix_loop, view.prefix_length) + tuple(
                        current[t.row_id] if t.private_loop is None else private[t.row_id[0], t.private_loop]
                        for t in view.tail)
            self.assertLess(sum(len(g.prefix) + len(g.tail) for g in groups),
                            sum(map(len, reference.values())))
            indexed = IndexedLayer(tuple(writes), tuple(groups))
            metadata = stage_indexed_layer(indexed, torch.device("cpu"), 163)
            pool = Pool()
            backend = CyclicTritonAttention(pool, None, {layer_id: metadata}, attention)
            layer = SimpleNamespace(layer_id=layer_id, is_cross_attention=False, k_scale=None,
                                    v_scale=None, sliding_window_size=-1, xai_temperature_len=-1,
                                    tp_q_head_num=2, qk_head_dim=4, v_head_dim=4, scaling=.5,
                                    logit_capping_method="tanh", logit_cap=0.)
            with self.assertRaisesRegex(ValueError, "must match"):
                backend.forward(q.flatten(1), k[:-1], v, layer, None)
            actual = backend.forward(q.flatten(1), k, v, layer, None).reshape_as(q)
            self.assertEqual(pool.calls, [layer_id, layer_id])
            def dense(query, i):
                path = list(reference[i])
                score = torch.einsum("hd,khd->hk", query, pool.keys[path]) * .5
                return torch.einsum("hk,khd->hd", score.softmax(-1), pool.values[path])

            expected = torch.stack([dense(row, i) for i, row in enumerate(q)])
            torch.testing.assert_close(actual, expected)
            for ids in ((0, 3, 6), tuple(range(len(q)))):
                native_rows = torch.tensor(ids)
                selected = frozenset(ids)
                self.assertEqual(indexed.paths(selected), {i: reference[i] for i in ids})
                metadata = stage_indexed_layer(indexed, torch.device("cpu"), 163, native_rows=selected)
                self.assertEqual(set(metadata.order.tolist()), set(range(len(q))) - selected)
                self.assertEqual(metadata.writes.tolist(), writes)

                def native_forward(query, k, v, layer, batch, save):
                    self.assertFalse(save)
                    return torch.stack([dense(row, i) for row, i in zip(query.reshape(-1, 2, 4), ids,
                                                                        strict=True)]).flatten(1)

                no_duplicate = attention if len(ids) < len(q) else lambda *a, **kw: self.fail("No packed queries")
                backend = CyclicTritonAttention(
                    pool, None, {layer_id: metadata}, no_duplicate,
                    native=(SimpleNamespace(forward=native_forward), None, native_rows),
                )
                torch.testing.assert_close(backend.forward(q.flatten(1), k, v, layer, None).reshape_as(q), expected)

    def test_indexed_keys_preserve_huginn_offsets_beyond_int32(self):
        from bench.recurrent.sglang_cyclic import IndexedGroup, IndexedLayer, stage_indexed_layer

        slot = 600_000
        layer = IndexedLayer((slot + 1,), (IndexedGroup((0,), (slot,), (slot + 1,), ((True,),)),))
        meta = stage_indexed_layer(layer, torch.device("cpu"), slot + 1)
        self.assertEqual(meta.kv_indices.dtype, torch.int64)
        self.assertEqual((meta.kv_indices * 5280).tolist(), [slot * 5280, (slot + 1) * 5280])
        self.assertEqual(meta.kv_indptr.dtype, torch.int32)

    def test_invalid_metadata_fails_before_any_forward(self):
        from bench.recurrent.sglang_cyclic import IndexedGroup, IndexedLayer, stage_indexed_layer

        device = torch.device("cpu")
        cases = (
            IndexedLayer((1, 1), (IndexedGroup((0, 1), (2,), (), ((), ())),)),
            IndexedLayer((1,), (IndexedGroup((0,), (), (1,), ((False,),)),)),
            IndexedLayer((1,), (IndexedGroup((0, 0), (1,), (), ((), ())),)),
            IndexedLayer((1,), (IndexedGroup((0,), (9,), (), ((),)),)),
        )
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                stage_indexed_layer(case, device, 8)


@skipUnless(os.environ.get("RECURRENT_CYCLIC_OURO"), "Set RECURRENT_CYCLIC_OURO for real SGLang CUDA parity")
class CyclicOuroCudaTest(TestCase):
    def test_causal_subset_matches_original_decode_and_returns_all_model_rows(self):
        from bench.recurrent.runtime import Prefill, Request
        from bench.recurrent.sglang_compat import DecodeRow
        from bench.recurrent.sglang_cyclic import IndexedGroup, IndexedLayer
        from bench.recurrent.sglang_ouro import load_sglang_ouro
        from bench.common import UPSTREAM

        self.assertEqual(torch.cuda.device_count(), 1)
        sys.path.insert(0, os.environ.get("RECURRENT_LOOPSPEC_REPO", str(UPSTREAM["loopspec"])))
        try:
            executor = load_sglang_ouro(os.environ["RECURRENT_CYCLIC_OURO"], 4, 96, 24)
        finally:
            sys.path.pop(0)
        requests = (Request("a", (101, 202, 303), 8), Request("b", (404, 505), 8))
        executor.prefill(tuple(Prefill(r, 4, ()) for r in requests))
        bridge, model = executor.bridge, executor.model
        tokens, positions = [606, 707, 808], [3, 2, 4]
        hidden = model.pre_executor.embed_tokens(executor._indices(tokens))
        slots = executor._allocate(2 * len(tokens))
        for loop in range(executor.depth):
            at = loop * executor.capacity
            prefix_a, prefix_b = (executor._phys(at + x for x in executor.sequences[r.request_id].prefix)
                                  for r in requests)
            s0, s1, s2, t0, t1, t2 = executor._phys(at + x for x in slots)
            writes = s0, s1, s2
            groups = (IndexedGroup((0, 2), prefix_a, (s0, s2), ((True, False), (True, True))),
                      IndexedGroup((1,), prefix_b, (s1,), ((True,),)))
            normal = (DecodeRow("a", tokens[0], positions[0], (*prefix_a, t0)),
                      DecodeRow("b", tokens[1], positions[1], (*prefix_b, t1)),
                      DecodeRow("a", tokens[2], positions[2], (*prefix_a, t0, t2)))
            # Native SGLang may reuse its input storage within a forward.
            expected = bridge.core(normal, hidden.clone()).hidden.clone()
            plan = IndexedLayer(writes, groups)
            by_layer = {layer.layer_id: plan for layer in model.attention_layers["recurrent"]}
            pool = bridge.runner.attn_backend.token_to_kv_pool
            dst = executor._indices(writes)
            with torch.inference_mode():
                for layer_id in by_layer:
                    for buffer in pool.get_kv_buffer(layer_id):
                        buffer.index_fill_(0, dst, float("nan"))
            actual = bridge.cyclic_role("recurrent", tokens, positions, by_layer, hidden.clone()).hidden
            post = bridge.post_only(tokens, positions)
            logits = [bridge.readout(executor.make_state(hidden=x, positions=post.positions), post)
                      for x in (expected, actual)]
            torch.testing.assert_close(logits[0], logits[1], rtol=8e-3, atol=.12)
            self.assertTrue(torch.equal(logits[0].argmax(-1), logits[1].argmax(-1)))
            self.assertEqual(len(logits[1]), len(tokens))
            hidden = expected
        executor.free.extend(slots)
        for r in requests:
            executor.close(r.request_id)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))
        _assert_cyclic_ar(self, executor, requests, draft_depth=1, width=5, interval=1)


@skipUnless(os.environ.get("RECURRENT_CYCLIC_HUGINN"), "Set RECURRENT_CYCLIC_HUGINN for real SGLang CUDA parity")
class CyclicHuginnCudaTest(TestCase):
    def test_batched_target_only_coda_and_m3_routing_against_shared_ar(self):
        from pathlib import Path

        from bench.common import ROOT, UPSTREAM, git_revision
        from bench.recurrent.runtime import Request
        from bench.recurrent.sglang_huginn import load_sglang_huginn, verify_huginn_backend

        self.assertEqual(torch.cuda.device_count(), 1)
        repo = Path(os.environ.get("RECURRENT_HUGINN_BACKEND_REPO", str(ROOT / "local/huginn_backends/loopspec")))
        verify_huginn_backend(repo, loopspec_commit=git_revision(UPSTREAM["loopspec"]),
                              copyloop_commit=git_revision(UPSTREAM["copyloop"]))
        sys.path.insert(0, str(repo))
        try:
            executor = load_sglang_huginn(os.environ["RECURRENT_CYCLIC_HUGINN"], 32, 160, 68,
                                          coda_depths=(), context=2048, seed=0, deterministic=True)
        finally:
            sys.path.pop(0)
        requests = (Request("a", (101, 202, 303, 404, 505), 12), Request("b", (606, 707), 8))
        _assert_cyclic_ar(self, executor, requests, draft_depth=4, width=16, interval=4)


def _assert_cyclic_ar(test, executor, requests, *, draft_depth, width, interval):
    from bench.recurrent.policies import GreedyPipeline
    from bench.recurrent.runtime import Runtime
    from bench.recurrent.sglang_loopcache import run_cyclic_sglang

    ar = Runtime(executor, len(requests), len(requests)).run(
        requests, lambda r: GreedyPipeline(r, executor.depth)).requests
    for w, gates in ((1, ()), (width, ()), (width, ((1, 1), (1, 1)))):
        with test.subTest(width=w, gates=gates):
            result = run_cyclic_sglang(executor, requests, draft_depth=draft_depth, width=w, interval=interval,
                                       policy="confidence", margin=.125, work_penalty=0, draft_gates=gates)
            test.assertEqual(result.max_forward_requests, len(requests))
            test.assertEqual({rid: r.tokens for rid, r in result.requests.items()},
                             {rid: ref.tokens for rid, ref in ar.items()})
            test.assertEqual({rid: r.stop for rid, r in result.requests.items()},
                             {rid: ref.stop for rid, ref in ar.items()})
            test.assertEqual(sorted(executor.free), list(range(executor.capacity)))
