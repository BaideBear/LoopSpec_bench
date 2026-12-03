"""Physical and target-output oracles for the capacity/copy factorial."""
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from scripts.probe_forest import ARMS, BULK_QUIET_ARMS, probe_depths, probe_row_capacity
from test_recurrent_quiet import work
from test_recurrent_quiet_execution import PhysicalBridge
from test_recurrent_sglang_huginn import HuginnTimelineTests


class LowLoadCopyTests(TestCase):
    def test_factorial_changes_only_declared_candidate_capacity_and_suffix_source(self):
        base = ARMS['feedback3r81624raw_shared_events']
        for n in (3, 16):
            for q in (0, 4):
                label = f'lowload_n{n}q{q}_quiet_metadata'
                arm, options, config = ARMS[label]
                self.assertEqual(arm, base[0])
                self.assertEqual(options, dict(base[1], suffix_budget=q))
                self.assertEqual(config, dict(base[2], cells_per_request=n+1, prune_nodes=n))
                self.assertEqual(BULK_QUIET_ARMS[label], 'metadata')
                self.assertEqual(probe_depths('huginn-3.5b', [label]), (32, (4, 8, 16, 24)))
                self.assertGreaterEqual(probe_row_capacity(32, 8, [label]), n+1)
                with self.assertRaises(ValueError):
                    probe_depths('ouro-1.4b', [label])

    def test_copy_factorial_preserves_physical_calls_and_exact_commits_with_metadata_reuse(self):
        requests = [Request('a', (2, 3, 1, 2, 3, 1), 22),
                    Request('b', (2, 3), 18, eos_ids=frozenset((5,))),
                    Request('c', (5, 6), 13)]
        def executor():
            bridge = PhysicalBridge(self)
            return bridge, HuginnTimelineTests.executor(32, 1024, (4,8,16,24,32), bridge)
        _, e = executor()
        ar = Runtime(e, 3, 3).run(requests, lambda r: GreedyPipeline(r, 32))
        target = {k:r.tokens for k,r in ar.requests.items()}
        for n in (3, 16):
            for q in (0, 4):
                runs = []
                for mode in (None, 'metadata'):
                    bridge, e = executor()
                    e.use_quiet_execution(mode)
                    _, opts, cfg = ARMS[f'lowload_n{n}q{q}']
                    controller = ForestController(32, (4,8), config=ForestConfig(**cfg), loopfill=opts)
                    result = Runtime(e, 3, 3*(n+1), quiet_window=8 if mode else 1).run(
                        requests, controller.make_policy, batch_policy=controller)
                    self.assertEqual({k:r.tokens for k,r in result.requests.items()}, target)
                    d = controller.diagnostics()
                    queries = sum(row['queries'] for row in d['suffix'].values())
                    if q:
                        self.assertGreater(queries, 0)
                        self.assertGreater(sum(row['created'] for row in d['suffix'].values()), 0)
                    else:
                        self.assertEqual(queries, 0)
                    self.assertTrue(all(event['kept'] <= event['budget'] for event in d['pruning']['trace']))
                    runs.append((work(result), bridge.core_trace, bridge.coda_decode, d['work'],
                                 d['suffix'], d['generation']))
                    self.assertFalse(e.sequences or e.request_coda_groups)
                    self.assertEqual(sorted(e.free), list(range(1024)))
                self.assertEqual(runs[0], runs[1], (n, q))
