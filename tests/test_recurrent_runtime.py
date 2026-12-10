from collections import Counter
from itertools import count, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.suffix import LocalSuffixIndex, SuffixEdge, SuffixIndex, best_suffix_tree


class OracleExecutor:
    """CPU oracle that also checks the runtime's causal view and lifetimes."""

    def __init__(self, predict=None):
        self.predict = predict or self.default_prediction
        self.prompts = {}
        self.nodes = {}
        self.batches = []
        self.admissions = []
        self.commits = []
        self.discarded = []

    @staticmethod
    def default_prediction(prefix, kind):
        token = (sum(prefix) + len(prefix)) % 67
        return Readout(token if kind == "target" else (token + 1) % 67)

    def prefill(self, batch):
        self.admissions.append(tuple(p.request.request_id for p in batch))
        for p in batch:
            self.prompts[p.request.request_id] = p.request.prompt
        return {p.request.request_id: self.predict(p.request.prompt, "target") for p in batch}

    def advance(self, batch):
        self.batches.append(batch)
        result = {}
        for lane in batch:
            request_id = lane.key[0]
            if lane.parent is None:
                parent_prefix, parent_loops = self.prompts[request_id], lane.loop + 1
            else:
                assert request_id == lane.parent[0]
                parent_prefix, parent_loops = self.nodes[lane.parent]
            assert parent_loops > lane.loop, (lane, parent_loops)
            assert len(parent_prefix) == lane.position, lane
            prefix = parent_prefix + (lane.token,)
            if lane.loop:
                assert self.nodes[lane.key] == (prefix, lane.loop)
            else:
                assert lane.key not in self.nodes
            self.nodes[lane.key] = prefix, lane.loop + 1
            if lane.readout is not None:
                result[lane.key] = self.predict(prefix, lane.readout)
        return result

    def retain(self, retention):
        assert set(retention.verified).isdisjoint(retention.discarded)
        self.commits.append(tuple(self.nodes[key][0][-1] for key in retention.verified))
        self.discarded.extend(retention.discarded)
        for key in retention.discarded:
            self.nodes.pop(key, None)

    def close(self, request_id):
        self.prompts.pop(request_id, None)
        self.nodes = {key: state for key, state in self.nodes.items() if key[0] != request_id}


class RuntimeTests(TestCase):
    def test_heterogeneous_batch_matches_independent_ar_after_rejections(self):
        requests = [Request("a", (2, 7), 7), Request("b", (5, 2, 9, 4, 8), 8)]
        executor = OracleExecutor()
        actual = Runtime(executor, 2, 12).run(requests, lambda r: GreedyPipeline(r, 4, (1, 2)))
        for r in requests:
            expected = Runtime(OracleExecutor(), 1, 1).run([r], lambda r: GreedyPipeline(r, 4))
            self.assertEqual(actual.requests[r.request_id].tokens, expected.requests[r.request_id].tokens)
        self.assertEqual(executor.admissions, [("a", "b")])
        self.assertGreater(actual.mixed_forwards, 0)
        self.assertTrue(executor.discarded)
        self.assertFalse(executor.nodes or executor.prompts)

    def test_fixed_admission_and_tick_replacement(self):
        requests = [
            Request("a", (1,), 2), Request("b", (6, 7), 4),
            Request("c", (5, 1, 3), 3, arrival_tick=2), Request("zero", (2,), 0, arrival_tick=2),
        ]
        executor = OracleExecutor()
        runtime = Runtime(executor, 2, 2)
        with self.assertRaisesRegex(ValueError, "fixed batch"):
            runtime.run(requests, lambda r: GreedyPipeline(r, 2))
        actual = runtime.run(requests, lambda r: GreedyPipeline(r, 2), continuous=True)
        self.assertEqual(executor.admissions, [("a", "b"), ("c",)])
        self.assertEqual(actual.requests["zero"].tokens, ())
        self.assertIsNone(actual.requests["zero"].ttft_seconds)
        self.assertGreater(actual.mixed_forwards, 2)

    def test_waiting_arrivals_keep_original_timestamps_and_followup_priority(self):
        clock = count()
        executor = OracleExecutor()
        runtime = Runtime(executor, 1, 1, clock=clock.__next__)
        first = Request("first", (2,), 4)
        requests = [
            Request("late", (4,), 1, arrival_tick=50), first,
            Request("queued", (7,), 1, arrival_tick=1), Request("resident", (9,), 1),
            Request("zero", (6,), 0, arrival_tick=1),
        ]

        def followup(request, result):
            if request is first:
                return Request("second", (*request.prompt, *result.tokens), 1)

        result = runtime.run(requests, lambda r: GreedyPipeline(r, 2), continuous=True, on_followup=followup)
        self.assertEqual(executor.admissions, [("first",), ("second",), ("resident",), ("queued",), ("late",)])
        self.assertEqual({
            rid: (r.ttft_seconds, r.request_seconds, r.tokens) for rid, r in result.requests.items()
        }, {
            "first": (2, 5, (3, 7, 15, 31)), "second": (1, 2, (63,)), "resident": (7, 8, (10,)),
            "queued": (7, 8, (8,)), "zero": (None, 8, ()), "late": (1, 2, (5,)),
        })
        self.assertEqual(result.elapsed_seconds, 17)

    def test_followup_uses_actual_completion_and_priority_with_chunked_prefill(self):
        class ChunkOracle(OracleExecutor):
            def prefill_chunks(self, chunks):
                assert sum(c.stop - c.start for c in chunks) <= 2
                return self.prefill(tuple(c.prefill for c in chunks if c.final))

        executor = ChunkOracle()
        runtime = Runtime(executor, 2, 2)
        first = Request("question/0", (1,), 1)
        requests = [first, Request("long", (7,), 6), Request("waiting", (11,), 1)]
        continuations = []

        def followup(request, result):
            if request == first:
                self.assertNotIn(first.request_id, executor.prompts)
                continuations.append(Request("question/1", (1, *result.tokens, 9), 2))
                return continuations[-1]
            return None

        result = runtime.run(requests, lambda r: GreedyPipeline(r, 2), continuous=True,
                             on_followup=followup, prefill_chunk_tokens=2)
        second, = continuations
        self.assertEqual(second.prompt[1:2], result.requests[first.request_id].tokens)
        self.assertEqual([rid for batch in executor.admissions for rid in batch],
                         ["question/0", "long", "question/1", "waiting"])
        self.assertGreater(result.interleaved_prefill_steps, 0)
        expected = Runtime(OracleExecutor(), 1, 1).run([second], lambda r: GreedyPipeline(r, 2))
        self.assertEqual(result.requests[second.request_id].tokens, expected.requests[second.request_id].tokens)
        self.assertFalse(executor.nodes or executor.prompts)

    def test_followup_cannot_reuse_any_request_id_or_run_in_fixed_batch(self):
        first = Request("first", (1,), 1)
        duplicate = Request("second", (2,), 1)
        executor = OracleExecutor()
        runtime = Runtime(executor, 2, 2)
        policy = lambda r: GreedyPipeline(r, 2)
        callback = lambda r, result: duplicate
        with self.assertRaisesRegex(ValueError, "continuous scheduling"):
            runtime.run([first], policy, on_followup=callback)
        with self.assertRaisesRegex(ValueError, "new ID"):
            runtime.run([first, duplicate], policy, continuous=True, on_followup=callback)
        self.assertFalse(executor.nodes or executor.prompts)

    def test_chunked_prefill_interleaves_without_admitting_unready_requests(self):
        class ChunkOracle(OracleExecutor):
            def __init__(self):
                super().__init__(self.scored_prediction)
                self.partial = {}
                self.trace = []

            @staticmethod
            def scored_prediction(prefix, kind):
                token = OracleExecutor.default_prediction(prefix, kind).token
                return Readout(token, ((token, 0.6), ((token + 1) % 67, 0.2)) if kind == "draft" else ())

            def prefill_chunks(self, chunks):
                readouts = {}
                self.trace.append(("prefill", tuple((c.prefill.request.request_id, c.start, c.stop) for c in chunks)))
                for c in chunks:
                    request = c.prefill.request
                    rid = request.request_id
                    assert self.partial.get(rid, 0) == c.start
                    if c.final:
                        self.partial.pop(rid, None)
                        readouts.update(self.prefill((c.prefill,)))
                    else:
                        self.partial[rid] = c.stop
                return readouts

            def advance(self, batch):
                self.trace.append(("decode", tuple(lane.key[0] for lane in batch)))
                assert not any(lane.key[0] in self.partial for lane in batch)
                return super().advance(batch)

        requests = [
            Request("short", (2, 7), 5),
            Request("long", tuple(range(11)), 6),
            Request("later", (8, 4, 1), 3, arrival_tick=1),
        ]
        executor = ChunkOracle()
        result = Runtime(executor, 2, 64).run(requests, lambda r: LoopFill(r, 4, (1, 2)),
                                             continuous=True, prefill_chunk_tokens=4)
        self.assertEqual(executor.trace[:3], [
            ("prefill", (("short", 0, 2), ("long", 0, 2))),
            ("decode", ("short",)),
            ("prefill", (("long", 2, 6),)),
        ])
        kind, decoded = executor.trace[3]
        self.assertEqual((kind, set(decoded)), ("decode", {"short"}))
        self.assertEqual(result.max_prefill_tokens, 4)
        self.assertEqual(result.prefill_steps, 5)
        self.assertGreaterEqual(result.interleaved_prefill_steps, 3)
        self.assertEqual(result.max_forward_requests, 2)
        for r in requests:
            reference = Request(r.request_id, r.prompt, r.max_new_tokens)
            expected = Runtime(OracleExecutor(), 1, 1).run([reference], lambda req: GreedyPipeline(req, 4))
            self.assertEqual(result.requests[r.request_id].tokens, expected.requests[r.request_id].tokens)
        self.assertFalse(executor.partial or executor.nodes or executor.prompts)

    def test_atomic_frontier_limit_and_error_cleanup(self):
        requests = [Request("a", (2,), 8), Request("b", (4,), 8)]
        executor = OracleExecutor()
        with self.assertRaisesRegex(ValueError, "exceeds the lane limit"):
            Runtime(executor, 2, 1).run(requests, lambda r: GreedyPipeline(r, 4, (1,)))
        self.assertFalse(executor.prompts or executor.nodes)
        executor = OracleExecutor()
        ok = Runtime(executor, 2, 1).run(requests, lambda r: GreedyPipeline(r, 3))
        self.assertEqual(ok.mixed_forwards, 0)
        for batch in executor.batches:
            self.assertEqual(len(batch), 1)
        self.assertEqual([b[0].key[0] for b in executor.batches[:6]], ["a", "b"] * 3)

    def test_suffix_prefers_better_total_score_not_longest_match(self):
        tree = best_suffix_tree((7, 8, 9), (7, 8, 9, 1, 4), ((5, 8, 9, 2, 3),), 4)
        self.assertEqual([edge.path for edge in tree], [(1,), (1, 4)])
        branch = best_suffix_tree(
            (7, 8, 9), (),
            ((7, 8, 9, 4, 1), (7, 8, 9, 4, 2), (7, 8, 9, 5, 3)), 3,
        )
        self.assertEqual([edge.path for edge in branch], [(4,), (4, 1), (4, 2)])
        self.assertAlmostEqual(branch[1].probability, 0.5)
        self.assertAlmostEqual(branch[1].score, 1 / 3)

    def test_suffix_node_budget_and_history_boundary(self):
        tree = best_suffix_tree((9,), (), ((9, 3, 4), (9,)), 8)
        self.assertEqual(tree, (SuffixEdge((3,), 0.5, 0.5),))
        self.assertEqual(best_suffix_tree((9,), (), ((9,), (3, 4)), 8), ())

    def test_suffix_postings_keep_terminal_matches_and_smallest_token_ties(self):
        history = SuffixIndex()
        for tokens in ((7, 9, 4), (7, 9, 2), (7, 9), (9,), (2, 7)):
            history.append_sequence(tokens)
        self.assertEqual(best_suffix_tree((9,), (), history, 4), (SuffixEdge((2,), .25, .25),))
        self.assertEqual(best_suffix_tree((7, 9), (), history, 4),
                         (SuffixEdge((2,), 1 / 3, 1 / 3), SuffixEdge((4,), 1 / 3, 1 / 3)))
        self.assertEqual(best_suffix_tree((9, 2), (), history, 4), (SuffixEdge((7,), .5, .5),))
        local = LocalSuffixIndex((7, 9))
        self.assertEqual(best_suffix_tree((7, 9), local, SuffixIndex(), 4), ())
        local.append(2)
        self.assertEqual(best_suffix_tree((7, 9), local, SuffixIndex(), 4), (SuffixEdge((2,), 1., 1.),))

    def test_indexed_suffix_matches_scanning_after_each_append(self):
        rng = Random(764)
        for _ in range(50):
            local = tuple(rng.randrange(5) for _ in range(rng.randrange(1, 40)))
            history = [tuple(rng.randrange(5) for _ in range(rng.randrange(40))) for _ in range(7)]
            a, b = LocalSuffixIndex(local), SuffixIndex()
            for tokens in history:
                b.append_sequence(tokens)
            for _ in range(10):
                query = local + tuple(rng.randrange(5) for _ in range(rng.randrange(4)))
                budget, limit = rng.randrange(9), rng.randrange(1, 65)
                self.assertEqual(best_suffix_tree(query, a, b, budget, limit),
                                 best_suffix_tree(query, local, history, budget, limit))
                token = rng.randrange(5)
                a.append(token)
                local += (token,)
                history.append(tuple(query[-3:]))
                b.append_sequence(history[-1])

    def test_suffix_skips_empty_and_duplicate_builds_without_dropping_terminal_denominators(self):
        from bench.recurrent import suffix

        sequence=tuple(range(1,97))
        with patch("bench.recurrent.suffix._candidate_tree", wraps=suffix._candidate_tree) as build:
            self.assertEqual(best_suffix_tree(sequence,LocalSuffixIndex(sequence),(),4),())
            self.assertEqual(build.call_count,0)
        sequence=tuple(range(1,33))+tuple(range(1,29))
        expected=tuple(SuffixEdge(tuple(range(29,30+i)),.5 if i==0 else 1.,.5) for i in range(4))
        with patch("bench.recurrent.suffix._candidate_tree", wraps=suffix._candidate_tree) as build:
            self.assertEqual(best_suffix_tree(sequence,LocalSuffixIndex(sequence),(),4),expected)
            self.assertEqual(build.call_count,4)
        index=SuffixIndex();index.append_sequence(sequence)
        self.assertEqual(best_suffix_tree(sequence,(),index,4),expected)

    def test_indexed_loopfill_preserves_full_tree_execution_trace(self):
        def predict(prefix, kind):
            token = (prefix[-1] + 1) % 5
            return Readout(token, ((token, 0.6), ((token + 1) % 5, 0.2)) if kind == "draft" else ())

        history = ((0, 1, 2, 3, 4), (3, 4, 0, 1, 2))
        index = SuffixIndex()
        for tokens in history:
            index.append_sequence(tokens)
        requests = [Request("a", (0, 1, 2, 3), 16), Request("b", (2, 3, 4, 0, 1), 21)]
        scan, indexed = OracleExecutor(predict), OracleExecutor(predict)
        for executor, indexed_history in ((scan, False), (indexed, True)):
            result = Runtime(executor, 2, 34).run(
                requests, lambda r: LoopFill(r, 4, (1, 2), indexed=indexed_history,
                                             history=index if indexed_history else history),
            )
            for request in requests:
                expected = tuple((request.prompt[-1] + i + 1) % 5 for i in range(request.max_new_tokens))
                self.assertEqual(result.requests[request.request_id].tokens, expected)
        self.assertTrue(scan.discarded)
        self.assertEqual((indexed.batches, indexed.commits, indexed.discarded),
                         (scan.batches, scan.commits, scan.discarded))

    def test_loopfill_figure_trace_and_eos(self):
        def predict(prefix, kind):
            current = prefix[-1]
            token = {9: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6}.get(current, 33)
            return Readout(token, ((token, 0.9), (25, 0.05)) if kind == "draft" else ())

        def retrieve(query, local, history, budget):
            if query[-1] == 1:
                return SuffixEdge((10,), 0.9, 0.9), SuffixEdge((10, 11), 1, 0.9)
            if query[-2:] == (1, 2):
                return (SuffixEdge((3,), 0.9, 0.9), SuffixEdge((3, 4), 1, 0.9),
                        SuffixEdge((3, 4, 12), 1, 0.9))
            return ()

        def make(r):
            return LoopFill(r, 3, (1,))

        request = Request("a", (8, 9), 6)
        executor = OracleExecutor(predict)
        with patch("bench.recurrent.policies.best_suffix_tree", side_effect=retrieve):
            report = Runtime(executor, 1, 17).run([request], make)
        self.assertEqual(report.requests["a"].tokens, (1, 2, 3, 4, 5, 6))
        self.assertEqual(report.requests["a"].loop_steps, 5)
        self.assertEqual(executor.commits[3], (2, 3, 4))
        self.assertTrue(any(
            lane.parent == parent.key and lane.loop == parent.loop
            for batch in executor.batches for lane in batch for parent in batch
        ))
        ar = Runtime(OracleExecutor(predict), 1, 1).run([request], lambda r: GreedyPipeline(r, 3))
        self.assertEqual(ar.requests["a"].loop_steps, 15)
        request = Request("a", (8, 9), 8, frozenset({4}))
        with patch("bench.recurrent.policies.best_suffix_tree", side_effect=retrieve):
            eos = Runtime(OracleExecutor(predict), 1, 17).run([request], make)
        self.assertEqual(eos.requests["a"].tokens, (1, 2, 3, 4))
        self.assertEqual(eos.requests["a"].stop, "eos")

    def test_loopfill_figure_style_trace_uses_real_suffix_retrieval(self):
        def predict(prefix, kind):
            token = {9: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6}.get(prefix[-1], 33)
            return Readout(token, ((token, 0.9), (25, 0.05)) if kind == "draft" else ())

        # The initial root retrieves the wrong suffix. Only the query through
        # the new shallow child finds the three-node continuation (match p=3).
        history = ((8, 9, 1, 10, 11), (9, 1, 2, 3, 4, 12))
        index = SuffixIndex()
        for sequence in history:
            index.append_sequence(sequence)
        req = Request("a", (8, 9), 6)
        traces = []
        for indexed, source in ((False, history), (True, index)):
            executor = OracleExecutor(predict)
            policy = LoopFill(req, 3, (1,), history=source, indexed=indexed, audit_emissions=True)
            result = Runtime(executor, 1, 17).run([req], lambda r: policy)
            self.assertEqual(result.requests["a"].tokens, (1, 2, 3, 4, 5, 6))
            self.assertEqual(result.requests["a"].loop_steps, 5)
            self.assertEqual([lane.token for lane in executor.batches[0]], [1, 10, 11])
            self.assertEqual(executor.commits[3], (2, 3, 4))
            self.assertEqual([event.output_index for event in policy.emissions], list(range(1, 6)))
            self.assertEqual([(e.source, e.shallow_depth, e.shallow_rank, e.completed_loops)
                              for e in policy.emissions],
                             [("shallow", 1, 1, 2), ("suffix", None, None, 3), ("suffix", None, None, 3),
                              ("shallow", 1, 1, 2), ("none", None, None, 0)])
            self.assertEqual([e.step for e in policy.emissions], [3, 4, 4, 4, 5])
            self.assertEqual([e.candidate_status for e in policy.emissions],
                             ["matched_computed"] * 4 + ["no_next_input"])
            self.assertEqual([e.first_proposed_step for e in policy.emissions[:3]], [1, 1, 1])
            self.assertFalse(policy.emissions[-1].has_next_input)
            self.assertIsNone(policy.emissions[-1].matched_node)
            self.assertEqual(result.requests["a"].loop_steps,
                             3 + sum(3 - event.completed_loops for event in policy.emissions[:-1]))
            traces.append((executor.batches, executor.commits, executor.discarded, policy.emissions))
        self.assertEqual(*traces)
        no_requery = LoopFill(req, 3, (1,), history=history, requery=False, audit_emissions=True)
        without = Runtime(OracleExecutor(predict), 1, 17).run([req], lambda r: no_requery)
        self.assertEqual(without.requests["a"].tokens, (1, 2, 3, 4, 5, 6))
        self.assertGreater(without.requests["a"].loop_steps, 5)
        self.assertEqual([e.completed_loops for e in no_requery.emissions], [2, 2, 2, 2, 0])

    def test_loopfill_emission_preserves_suffix_origin_on_shallow_rescore_and_eos(self):
        request = Request("a", (8, 9), 8, frozenset({2}))
        policy = LoopFill(request, 3, (1, 2), history=((9, 1, 2, 5),), audit_emissions=True)

        def predict(prefix, kind):
            token = {9: 1, 1: 2}.get(prefix[-1], 5)
            return Readout(token, ((token, 0.9), (25, 0.05)) if kind == "draft" else ())

        actual = Runtime(OracleExecutor(predict), 1, 17).run([request], lambda r: policy)
        self.assertEqual(actual.requests["a"].tokens, (1, 2))
        event, = policy.emissions
        self.assertEqual((event.source, event.completed_loops, event.step), ("suffix", 3, 3))
        self.assertIsNotNone(event.matched_node)
        self.assertFalse(event.has_next_input)
        self.assertEqual(event.candidate_status, "no_next_input")
        self.assertEqual((event.first_proposed_step, event.matched_proposed_step), (0, 0))

    def test_loopfill_emission_distinguishes_unproposed_and_capacity_pruned(self):
        request = Request("a", (9,), 4)

        def predict(prefix, kind):
            token = {9: 1, 1: 2, 2: 3, 3: 4, 8: 8}[prefix[-1]]
            top = ((8, 0.9), (2, 0.1)) if prefix[-1] == 1 else ((8, 0.9),)
            return Readout(token, top if kind == "draft" else ())

        traces = []
        for audit in (False, True):
            executor = OracleExecutor(predict)
            policy = LoopFill(request, 3, (1,), nodes=1, suffix_budget=0, audit_emissions=audit)
            result = Runtime(executor, 1, 8).run([request], lambda _: policy)
            self.assertEqual(result.requests["a"].tokens, (1, 2, 3, 4))
            traces.append((executor.batches, executor.commits, executor.discarded))
        self.assertEqual(*traces)
        pruned, missing, last = policy.emissions
        self.assertEqual(pruned.candidate_status, "capacity_pruned")
        self.assertEqual((pruned.first_proposed_step, pruned.matched_proposed_step, pruned.capacity_prunes),
                         (1, None, 1))
        self.assertEqual(missing.candidate_status, "not_proposed")
        self.assertEqual((missing.first_proposed_step, missing.capacity_prunes), (None, 0))
        self.assertEqual(last.candidate_status, "no_next_input")

    def test_loopfill_emission_separates_first_and_recreated_candidate(self):
        request = Request("a", (9,), 3)
        policy = LoopFill(request, 3, (1, 2), nodes=1, suffix_budget=0, audit_emissions=True)
        root_drafts = 0

        def predict(prefix, kind):
            nonlocal root_drafts
            token = {9: 1, 1: 2, 2: 3, 8: 8}[prefix[-1]]
            if kind != "draft" or prefix[-1] != 1:
                return Readout(token, ((8, 0.9),) if kind == "draft" else ())
            root_drafts += 1
            return Readout(token, ((8, 0.9), (2, 0.1)) if root_drafts == 1 else ((2, 0.9),))

        result = Runtime(OracleExecutor(predict), 1, 8).run([request], lambda _: policy)
        self.assertEqual(result.requests["a"].tokens, (1, 2, 3))
        hit = policy.emissions[0]
        self.assertEqual((hit.candidate_status, hit.completed_loops), ("matched_computed", 1))
        self.assertEqual((hit.first_proposed_step, hit.matched_proposed_step, hit.capacity_prunes), (1, 2, 1))

    def test_loopfill_zero_budget_matches_ar_work(self):
        request = Request("a", (2, 1, 2, 1), 8)
        executor = OracleExecutor()
        loopfill = Runtime(executor, 1, 1).run([request], lambda r: LoopFill(r, 4, (1, 2), nodes=0))
        ar = Runtime(OracleExecutor(), 1, 1).run([request], lambda r: GreedyPipeline(r, 4))
        self.assertEqual(loopfill.requests["a"].tokens, ar.requests["a"].tokens)
        self.assertEqual(loopfill.requests["a"].loop_rows, ar.requests["a"].loop_rows)

    def test_request_local_predictions_are_order_independent(self):
        requests = [Request(str(i), (i, i + 1), 8) for i in range(4)]
        executor = OracleExecutor()
        a = Runtime(executor, 4, 10).run(requests, lambda r: GreedyPipeline(r, 4, (1, 2)))
        b = Runtime(OracleExecutor(), 4, 21).run(list(reversed(requests)),
                                                 lambda r: GreedyPipeline(r, 4, (1, 2)))
        self.assertEqual({k: v.tokens for k, v in a.requests.items()},
                         {k: v.tokens for k, v in b.requests.items()})
        self.assertEqual(Counter(k for batch in executor.batches for k, _ in (lane.key for lane in batch)),
                         {k: v.loop_rows for k, v in a.requests.items()})

    def test_matrix_tree_and_packed_policies_preserve_request_traces_when_rows_move(self):
        from bench.recurrent.benchmark import ADAPTIVE_PACKLOOP, HUGINN_DEPTH, MATRIX_READY_METHODS, policy_for
        from bench.recurrent.packloop import PackLoopEOQ

        class TraceOracle(OracleExecutor):
            def __init__(self):
                super().__init__(self.predict_token)
                self.retention_trace = []

            @staticmethod
            def predict_token(prefix, kind):
                target = (sum(prefix) + 5 * len(prefix)) % 67
                wrong = kind == "draft" and (prefix[0] + len(prefix)) % 3 != 0
                token = (target + int(wrong)) % 67
                top = ((token, 0.8),) if kind == "draft" else ()
                return Readout(token, top, advantage=0.75)

            def retain(self, retention):
                self.retention_trace.append(retention)
                super().retain(retention)

            def per_request_trace(self, rid):
                trace = []
                for action in self.retention_trace:
                    verified = tuple(key for key in action.verified if key[0] == rid)
                    discarded = frozenset(key for key in action.discarded if key[0] == rid)
                    if verified or discarded:
                        trace.append((verified, discarded))
                return trace

        depth = 4
        original = [
            Request("long", (1, 2, 3, 1, 2, 3, 1, 2), 17),
            Request("short", (2, 3), 19, frozenset({21})),
            Request("middle", (3, 2, 1, 3, 2), 13),
        ]
        expected = {
            r.request_id: Runtime(TraceOracle(), 1, 1).run([r], lambda req: GreedyPipeline(req, depth))
            .requests[r.request_id]
            for r in original
        }
        self.assertEqual(expected["short"].stop, "eos")
        for (model_depth, draft), method in product(
            ((depth, 1), (HUGINN_DEPTH, 8)), (*MATRIX_READY_METHODS, *ADAPTIVE_PACKLOOP),
        ):
            with self.subTest(depth=model_depth, method=method):
                by_order = []
                for requests in (original, original[1:] + original[:1], list(reversed(original))):
                    executor = TraceOracle()
                    runtime = Runtime(executor, len(requests), 256, clock=count().__next__)
                    if method in ADAPTIVE_PACKLOOP:
                        controller = PackLoopEOQ(
                            model_depth, draft, lambda contexts, width: (1., 2.), narrow_at=3,
                            packed=method.endswith("_packed"), screen_all=model_depth != HUGINN_DEPTH,
                        )
                        result = runtime.run(requests, controller.make_policy, batch_policy=controller)
                    else:
                        result = runtime.run(requests, policy_for(method, draft, depth=model_depth))
                    self.assertEqual(executor.admissions, [tuple(r.request_id for r in requests)])
                    self.assertEqual(result.max_forward_requests, len(requests))
                    self.assertFalse(executor.nodes or executor.prompts)
                    for rid, observed in result.requests.items():
                        self.assertEqual((observed.tokens, observed.stop), (expected[rid].tokens, expected[rid].stop))
                    self.assertTrue(any(
                        {keep[0] for keep in action.verified} - {drop[0] for drop in action.discarded}
                        for action in executor.retention_trace if action.discarded
                    ))
                    by_order.append({rid: executor.per_request_trace(rid) for rid in expected})
                self.assertEqual(by_order, [by_order[0]] * 3)
