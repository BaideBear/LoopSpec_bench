from random import Random
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from bench.recurrent.loopcache_cyclic import (
    AttentionView, CyclicPass, CyclicReadout, CyclicRow, LoopCacheCyclic, PrefixKV, TailKV,
    coda_views, core_views, pack_cyclic_views,
)
from bench.recurrent.runtime import Request
from test_recurrent_loopcache import NATIVE, load_pinned_decoder, torch


class CyclicRoutingTests(TestCase):
    def test_m3_only_switches_selected_layers_and_never_reads_rejected_draft(self):
        keys = tuple(("a", i) for i in range(5))

        def row(i, branch, loop, readout):
            return CyclicRow(keys[i], None if i == 0 else keys[i - 1], 10 + i, i,
                             branch, loop, False, readout, None)

        a, b = row(0, "trusted", 1, "draft"), row(1, "trusted", 1, "draft")
        c, d = row(1, "spec", 3, "draft"), row(3, "spec", 3, "draft")
        plan = CyclicPass(1, 4, 10, (a, b, c, d), keys)
        m2 = core_views(plan)
        self.assertEqual(m2[b.id], AttentionView(1, 12, (), True))
        self.assertEqual(m2[d.id], AttentionView(1, 12, (TailKV(13, d.id),), False))
        self.assertEqual(m2[c.id], AttentionView(1, 11, (TailKV(11, c.id),), False))

        private = {(("a", 99), 3), (keys[2], 3)}
        m3 = core_views(plan, gate=(1, 1), cached_draft=private)
        self.assertEqual(m3[b.id], m2[b.id])
        self.assertEqual(m3[d.id], AttentionView(
            3, 10, (TailKV(10, a.id), TailKV(11, c.id, 3),
                    TailKV(12, (keys[2], "spec"), 3), TailKV(13, d.id, 3)), False, True,
        ))
        self.assertEqual(m3[c.id], AttentionView(
            3, 10, (TailKV(10, a.id), TailKV(11, c.id, 3)), False, True,
        ))
        # A gate can suppress own-depth reads but must still stage private K/V.
        self.assertEqual(core_views(plan, gate=(0, 1), cached_draft=private)[d.id],
                         AttentionView(1, 12, (TailKV(13, d.id),), False, True))
        self.assertEqual(core_views(plan, gate=(1, 1), cached_draft={(("a", 99), 3)})[d.id].tail,
                         (TailKV(10, a.id), TailKV(11, c.id, 3), TailKV(13, d.id, 3)))
        self.assert_packed_matches(plan, m2, 1)
        self.assert_packed_matches(plan, m3, 2)

    def test_huginn_coda_temporary_rows_keep_their_own_same_position_kv(self):
        a = CyclicRow(("a", 0), None, 10, 0, "trusted", 1, False, "draft", 1)
        b = CyclicRow(("a", 1), a.key, 11, 1, "trusted", 1, False, "draft", None)
        c = CyclicRow(b.key, a.key, 11, 1, "spec", 2, False, "draft", None)
        d = CyclicRow(("a", 2), b.key, 12, 2, "spec", 1, False, None, None)
        lineage = (a.key, b.key, d.key)
        mid = coda_views(CyclicPass(1, 4, 10, (a, b, c, d), lineage))
        self.assertEqual(mid[c.id], AttentionView(
            None, 10, (TailKV(10, a.id), TailKV(11, c.id)), False,
        ))
        self.assertNotIn(d.id, mid)
        end = coda_views(CyclicPass(3, 4, 10, (a, b, c, d), lineage))
        self.assertEqual(end[b.id], AttentionView(None, 12, (), True))
        self.assertEqual(end[c.id], AttentionView(None, 11, (TailKV(11, c.id),), False))
        self.assert_packed_matches(CyclicPass(1, 4, 10, (a, b, c, d), lineage), mid, 1)
        self.assert_packed_matches(CyclicPass(3, 4, 10, (a, b, c, d), lineage), end, 1)

    def assert_packed_matches(self, plan, views, groups):
        packed = pack_cyclic_views(plan, views)
        self.assertEqual(len(packed), groups)
        seen = set()
        for group in packed:
            self.assertEqual(len(group.tail), len(set(group.tail)))
            for row, mask in zip(group.rows, group.tail_mask, strict=True):
                view = views[row.id]
                self.assertNotIn(row.id, seen)
                seen.add(row.id)
                self.assertEqual(group.prefix_loop, view.prefix_loop)
                tail = tuple(kv for kv, live in zip(group.tail, mask, strict=True) if live)
                expected = tuple(PrefixKV(pos) for pos in range(group.prefix_length, view.prefix_length))
                self.assertEqual(tail, expected + view.tail)
        self.assertEqual(seen, views.keys())


@skipUnless(torch is not None and (NATIVE / "decoder.py").is_file(), "Requires pinned LoopCache and PyTorch")
class CyclicDifferentialTests(TestCase):
    def test_huginn_m2_m3_coda_matches_pinned_decoder_through_rollback(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        depth, width, budget, capacity = 32, 16, 20, 64
        requests = [Request(str(i), (i,) * size, budget, frozenset({0}))
                    for i, size in enumerate((3, 6, 9), start=1)]

        def scores(token, position, age):
            gold = (token * 2 + position + 1) % 11
            # Keep a wrong shallow prediction long enough for its child to use coda.
            pred = (gold + 1) % 11 if age < depth and position % 3 else gold
            values = torch.full((11,), 0.625 if (position + age) % 2 else 0.875)
            values[pred] = 1.0
            return values

        for method in (2, 3):
            for draft in (8, 16):
                with self.subTest(method=method, draft=draft):
                    coverage = set()
                    transient_keys = set()

                    def periodic(model, cache, slot, q, k, v, positions, write, ends, mask, *opts):
                        return torch.zeros_like(q)

                    def own_attention(q, k, v, ends, *args):
                        if (ends >= 0).any():
                            coverage.add("m3-own-depth")
                        return torch.zeros_like(q)

                    decoder = load_pinned_decoder(
                        "decoder", "CyclicDecoder", shared_prefix=own_attention, periodic=periodic,
                    )
                    states = [LoopCacheCyclic(r, depth, draft, width=width, interval=4, policy="confidence",
                                              margin=0.125, work_penalty=0) for r in requests]
                    case = self

                    class Model:
                        family, device, dtype = "huginn", torch.device("cpu"), torch.float32
                        batch_size, n_pre, n_core, core_start, total_depth = len(requests), 0, 2, 0, depth
                        config = SimpleNamespace(hidden_size=3)
                        slot_devices = dict.fromkeys(range(depth * n_core), "cpu")
                        context_parallel = None
                        state_bank = (torch.zeros(capacity, config.hidden_size),)
                        inner = SimpleNamespace(
                            prelude=(), core_block=(None, None), coda=(None,), ln_f=lambda x: x,
                            wte=lambda ids: torch.stack((ids, ids * 0, ids * 0), dim=-1).float(),
                            adapter=lambda x: torch.stack((x[..., 3], x[..., 1], x[..., 2]), dim=-1),
                        )

                        def __init__(self):
                            self.model = SimpleNamespace(lm_head=self.head, emb_scale=1.0)
                            self.final_writes = set()

                        def batch_freqs(self, x, positions):
                            return None

                        def _batch_layer(self, name, block, x, rope, cache, slot, positions, valid):
                            native = self.native
                            if slot >= 0:
                                kv = positions[:, None, :, None].float()
                                native.attention(kv, kv, kv, cache, slot, positions, valid)
                                if slot % self.n_core == 0:
                                    return torch.stack((x[..., 0], positions, x[..., 2] + 1), dim=-1)
                                return x
                            for b, plan in enumerate(self.plans):
                                indices = valid[b].nonzero().flatten().tolist()
                                if plan is None:
                                    case.assertFalse(indices)
                                    continue
                                views = coda_views(plan)
                                mapped = {row.position - plan.base + (0 if row.trusted else width): row
                                          for row in plan.rows if row.readout}
                                case.assertEqual(indices, sorted(mapped))
                                for j, row in mapped.items():
                                    view = views[row.id]
                                    case.assertEqual((int(positions[b, j]), int(x[b, j, 0]), int(x[b, j, 2])),
                                                     (row.position, row.token, row.loop + 1))
                                    expected = (int(native.ends[b, j]) + 1, bool(native.write[b, j]))
                                    case.assertEqual((view.prefix_length, view.write_prefix), expected)
                                    mask = native.mask[b, j].nonzero().flatten().tolist()
                                    tail = sorted((mapped[k].position, mapped[k].id) for k in mask)
                                    case.assertEqual([(ref.position, ref.row_id) for ref in view.tail], tail)
                                    if view.write_prefix:
                                        self.final_writes.add(row.key)
                                    elif not row.trusted:
                                        transient_keys.add(row.key)
                                    if j >= width and j - width in mapped and not view.write_prefix:
                                        coverage.add("overlapping-coda")
                            return x

                        @staticmethod
                        def head(x):
                            return torch.stack([torch.stack([scores(*row.int().tolist()) for row in batch])
                                                for batch in x])

                    model = Model()
                    kv = {slot: torch.zeros(len(requests), 1, capacity, 1) for slot in range(depth * model.n_core)}
                    prepared = SimpleNamespace(
                        capacity=capacity, cache=SimpleNamespace(keys=kv, values=kv),
                        lengths=torch.tensor([len(r.prompt) for r in requests]),
                        logits=torch.nn.functional.one_hot(torch.tensor([r.prompt[-1] for r in requests]), 11),
                    )
                    model.native = native = decoder(model, prepared, budget, dict(
                        max_active=width, draft_depth=draft, readout_interval=4, cyclic_policy="confidence",
                        margin=0.125, work_penalty=0, split_size=1024, draft_full_layers=2 if method == 3 else 0,
                        draft_full_gate=((1, 1), (1, 1)),
                    ), (0,))
                    for state, request in zip(states, requests, strict=True):
                        state.start(request.prompt[-1])
                    for tick in range(budget * depth):
                        if all(s.stop for s in states):
                            break
                        model.plans = [state.plan() if state.stop is None else None for state in states]
                        model.final_writes.clear()
                        native.tick(tick % depth)
                        for i, (state, plan) in enumerate(zip(states, model.plans, strict=True)):
                            if plan is not None:
                                reads = {}
                                for row in plan.rows:
                                    if row.readout:
                                        logits = scores(row.token, row.position, row.loop + 1)
                                        values, tokens = logits.topk(2)
                                        reads[row.id] = CyclicReadout(int(tokens[0]),
                                            float(values[0] - logits[row.compare_token])
                                            if row.compare_token is not None else 0, float(values[0] - values[1]))
                                delta = state.step(plan, reads)
                                self.assertLessEqual(set(delta.verified), model.final_writes)
                                if delta.verified:
                                    coverage.add("committed-coda")
                                if transient_keys.intersection(delta.discarded) and not state.stop:
                                    coverage.add("coda-rollback")
                            self.assertEqual(state.output, native.output[i, :native.count[i]].tolist())
                            self.assertEqual(state.stop is not None, bool(native.finished[i]))
                    self.assertTrue(native.finished.all())
                    self.assertGreaterEqual(coverage, {"overlapping-coda", "committed-coda", "coda-rollback"})
                    self.assertEqual("m3-own-depth" in coverage, method == 3)

    def test_m3_tails_match_pinned_routed_kv_before_and_after_invalidation(self):
        traces = {}

        def native_attention(q, k, v, ends, tail_k, tail_v, mask, split_size, probability_mode):
            for i in range(q.shape[2]):
                end = int(ends[0, i])
                if end >= 0:
                    traces[int(q[0, 0, i, 0])] = (int(k[0, 0, 0, 0]) // 100, end + 1,
                                                  tuple(tail_k[0, 0, mask[0, i], 0].int().tolist()))
            return torch.zeros_like(q)

        decoder = load_pinned_decoder("decoder", "CyclicDecoder", shared_prefix=native_attention)
        routed = decoder.attention.__globals__["RoutedKV"]
        depth, width, base = 4, 4, 10
        keys = tuple(("a", i) for i in range(width))
        model = SimpleNamespace(core_start=0, n_core=1, device=torch.device("cpu"),
                                slot_devices={i: "cpu" for i in range(depth)}, context_parallel=None)
        cache_keys = {i: (torch.arange(30) + i * 100).float().view(1, 1, -1, 1) for i in range(depth)}
        engine = SimpleNamespace(model=model, width=width, depth=depth, cache=SimpleNamespace(
            keys=cache_keys, values=cache_keys), prompt_length=torch.tensor([base]), count=torch.tensor([1]),
            split_size=1024, probability_mode="single", lanes=torch.arange(width)[None])
        banks = routed(engine, {"draft_full_layers": 1, "draft_full_gate": (1, 1)})
        pos = torch.arange(base, base + width)[None]
        positions = torch.cat((pos, pos), 1)
        queries = torch.arange(2 * width).float().view(1, 1, -1, 1)
        kv = queries + 500
        route_keys, route_values, tags = banks.pools[0]
        route_keys.zero_()
        route_values.zero_()
        history = {}
        for phase, trusted, spec in ((1, (0, 1), ((1, 3), (3, 3))), (3, (0, 1, 2), ((1, 0), (3, 0)))):
            traces.clear()
            known = keys if phase == 1 else (*keys[:2], ("a", 99), ("a", 100))
            cached = {(keys[2], 3), (keys[0], 0)}
            history[keys[2], 3] = 727
            history[keys[0], 0] = 800
            for (key, loop), value in history.items():
                position = base + keys.index(key)
                index = loop * width + position % width
                route_keys[0, 0, index, 0] = route_values[0, 0, index, 0] = value
                tags[0, index] = position
            if phase == 3:
                banks.invalidate(torch.tensor([base + 2]))
            trusted_mask = torch.tensor([[i in trusted for i in range(width)]])
            spec_mask = torch.tensor([[i in dict(spec) for i in range(width)]])
            write = torch.cat((trusted_mask, torch.zeros_like(trusted_mask)), 1)
            primary = torch.cat((torch.zeros_like(spec_mask), spec_mask), 1)
            decoder.set_attention(engine, positions, torch.cat((trusted_mask, spec_mask), 1), write,
                                  torch.tensor([base + len(trusted)]), primary)
            engine.core_phase, engine.spec_valid = phase, spec_mask
            engine.spec_depth = torch.tensor([[dict(spec).get(i, 0) for i in range(width)]])
            engine.trusted_count = torch.tensor([len(trusted)])

            rows = tuple(
                CyclicRow(known[i], None if i == 0 else known[i - 1], base + i, i, branch, d, False, None, None)
                for branch, pairs in (("trusted", [(i, phase) for i in trusted]), ("spec", spec))
                for i, d in pairs
            )
            plan = CyclicPass(phase, depth, base, rows, known)
            views = core_views(plan, gate=(1, 1), cached_draft=cached)
            banks.apply(torch.empty_like(queries), engine, queries, kv, kv, phase)
            indices = {row.id: row.position - base + (0 if row.trusted else width) for row in rows}
            current = {(row.key, row.loop): int(kv[0, 0, indices[row.id], 0])
                       for row in rows if not row.trusted}
            for row in rows:
                if row.trusted:
                    continue
                view = views[row.id]
                values = tuple(
                    int(kv[0, 0, indices[tail.row_id], 0]) if tail.private_loop is None
                    else (current | history)[tail.row_id[0], tail.private_loop]
                    for tail in view.tail
                )
                self.assertEqual(traces[indices[row.id]], (view.prefix_loop, view.prefix_length, values))

    def test_batched_phases_and_m2_masks_match_pinned_decoder(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        decoder = load_pinned_decoder("decoder", "CyclicDecoder")
        rng = Random(719)
        observed = set()
        scenarios = [(4, 1, 1, 5, "confidence", 0.125, 0), (8, 2, 2, 7, "cost", 0, 0.1),
                     (5, 2, 1, 4, "depth_cost", 0.125, 0.01), (4, 1, 1, 1, "spec", 0.125, 0),
                     (6, 3, 2, 3, "confidence_cost", 0.15, 0.01), (4, 1, 1, 3, "spec", 0.05, 0),
                     (4, 1, 1, 5, "trusted", 0.125, 0)]
        for depth, draft, interval, width, policy, margin, penalty in scenarios:
            with self.subTest(depth=depth, draft=draft, interval=interval, width=width, policy=policy):
                budget = 33
                eos = frozenset({6}) if policy == "cost" else frozenset()
                reqs = [Request(str(i), tuple(rng.randrange(11) for _ in range(2 + 2 * i)), budget, eos)
                        for i in range(3)]
                actual = [LoopCacheCyclic(r, depth, draft, width=width, interval=interval, policy=policy,
                                         margin=margin, work_penalty=penalty) for r in reqs]

                def scores(token, position, age):
                    gold = (token * 2 + position + 1) % 11
                    noisy = policy != "trusted" and age < depth and (position + age) % 3
                    pred = (gold + 1) % 11 if noisy else gold
                    gap = 0.125 if (position + age) % 2 else 0.375
                    values = torch.full((11,), 1.0 - gap)
                    values[pred] = 1.0
                    return values

                class Model:
                    family, device, dtype = "ouro", torch.device("cpu"), torch.float32
                    batch_size, n_core, total_depth = len(reqs), 1, depth
                    config = SimpleNamespace(hidden_size=3)
                    inner = SimpleNamespace(layers=(None,), norm=lambda x: x, embed_tokens=lambda tokens:
                                            torch.stack((tokens, tokens * 0, tokens * 0), dim=-1).float())

                    def __init__(self):
                        self.model = SimpleNamespace(lm_head=self.head)

                    def batch_freqs(self, x, positions):
                        return None

                    def _batch_layer(self, name, block, x, rope, cache, phase, positions, valid):
                        native = self.native
                        for b, plan in enumerate(self.plans):
                            indices = valid[b].nonzero().flatten().tolist()
                            if plan is None:
                                assert not indices
                                continue
                            views = core_views(plan)
                            self_case.assertEqual(len(indices), len(plan.rows))
                            for j, row in zip(indices, plan.rows, strict=True):
                                trusted = j < width
                                self_case.assertEqual(
                                    (row.position, row.token, row.loop, row.trusted),
                                    (int(positions[b, j]), int(x[b, j, 0]), int(x[b, j, 2]), trusted),
                                )
                                view = views[row.id]
                                mask = native.mask[b, j].nonzero().flatten().tolist()
                                expected_tail = sorted((int(positions[b, k]), k < width) for k in mask)
                                self_case.assertEqual((view.prefix_loop, view.prefix_length, view.write_prefix),
                                                      (phase, int(native.ends[b, j]) + 1, bool(native.write[b, j])))
                                self_case.assertEqual([(ref.position, ref.row_id[1] == "trusted")
                                                        for ref in view.tail], expected_tail)
                        return torch.stack((x[..., 0], positions, x[..., 2] + 1), dim=-1)

                    @staticmethod
                    def head(x):
                        return torch.stack([torch.stack([scores(*row.int().tolist()) for row in batch])
                                            for batch in x])

                self_case = self
                model = Model()
                first = [r.prompt[-1] for r in reqs]
                prepared = SimpleNamespace(capacity=100, cache=None, lengths=torch.tensor([len(r.prompt) for r in reqs]),
                                           logits=torch.nn.functional.one_hot(torch.tensor(first), 11))
                model.native = native = decoder(model, prepared, budget,
                    dict(max_active=width, draft_depth=draft, readout_interval=interval, cyclic_policy=policy,
                         margin=margin, work_penalty=penalty, split_size=1024), tuple(eos))
                for state, token in zip(actual, first, strict=True):
                    state.start(token)
                for tick in range(budget * depth):
                    if all(s.stop for s in actual):
                        break
                    model.plans = [s.plan() if s.stop is None else None for s in actual]
                    native.tick(tick % depth)
                    for index, (state, plan) in enumerate(zip(actual, model.plans, strict=True)):
                        if plan is not None:
                            reads = {}
                            for row in plan.rows:
                                if row.readout is None:
                                    continue
                                x = scores(row.token, row.position, row.loop + 1)
                                values, proposals = torch.topk(x, 2)
                                reads[row.id] = CyclicReadout(int(proposals[0]),
                                    float(values[0] - x[row.compare_token]) if row.compare_token is not None else 0,
                                    float(values[0] - values[1]))
                            delta = state.step(plan, reads)
                            if len(delta.verified) > 1:
                                observed.add("burst")
                            if delta.discarded and not state.stop:
                                observed.add("rollback")
                            if any(not r.trusted for r in plan.rows):
                                observed.add("spec")
                        self.assertEqual(state.output, native.output[index, :native.count[index]].tolist())
                        self.assertEqual(state.stop is not None, bool(native.finished[index]))
                        if state.stop:
                            continue
                        live = native.valid[index]
                        fields = (native.tokens, native.spec_depth, native.trusted_active, native.merged, native.fresh)
                        self.assertEqual([(c.token, c.spec_depth, c.trusted, c.merged, c.fresh) for c in state.frontier],
                                         list(zip(*(values[index, live].tolist() for values in fields))))
                self.assertTrue(native.finished.all())
                for state, request, token in zip(actual, reqs, first, strict=True):
                    ar = [token]
                    while len(ar) < request.max_new_tokens and ar[-1] not in request.eos_ids:
                        position = len(request.prompt) + len(ar) - 1
                        ar.append(int(scores(ar[-1], position, depth).argmax()))
                    self.assertEqual(state.output, ar)
        self.assertEqual(observed, {"burst", "rollback", "spec"})
