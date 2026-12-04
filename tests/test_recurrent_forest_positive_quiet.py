from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_quiet import work
from test_recurrent_quiet_execution import PhysicalBridge
import test_recurrent_sglang_huginn as huginn_tests


class PositiveQuietTests(TestCase):
    def test_aliases_change_only_threshold_and_share_public_execution(self):
        from scripts.probe_forest import ARMS, BULK_QUIET_ARMS
        for base in ('load_joint16', 'load_joint16local'):
            for suffix in ('', '_ouro'):
                original = ARMS[base+suffix]
                candidate = ARMS[base+'_positive'+suffix]
                self.assertEqual(candidate[:2], original[:2])
                self.assertEqual(candidate[2], dict(original[2], min_confidence=1e-12))
            self.assertEqual(BULK_QUIET_ARMS[base+'_positive_quiet_metadata'], 'metadata')

    def test_floor_is_checked_even_when_every_node_fits_budget(self):
        c = ForestController(32, (8, 16), config=ForestConfig(9, prune_nodes=8,
                             fast_prepare=True, min_confidence=.2), loopfill=dict(suffix_budget=0))
        p = c.make_policy(Request('a', (1, 2), 30)); p.start(1)
        good = p._new(2, p.nodes[p.root], .4)
        bad = p._new(3, good, .4)
        self.assertEqual(c.quiet_horizon([p], [p.plan()], 8), 1)
        delta = c.prepare([p])
        self.assertIn(bad.key, delta.discarded)
        self.assertEqual(set(p.nodes), {p.root, good.key})
        self.assertEqual(c.quiet_horizon([p], [p.plan()], 8), 8)
        c.prepare([p])
        self.assertEqual(c.unpruned_prepares, 1)

    def test_threshold_quiet_and_metadata_match_every_physical_forward(self):
        requests = [Request('a', (2, 3, 1, 2), 25), Request('b', (3, 4), 18),
                    Request('c', (4, 5), 12, eos_ids=frozenset((9,)))]
        for allocation in ('global', 'independent'):
            for floor in (1e-12, .2, .8):
                runs = []
                for mode, fast in ((None, False), (None, True), ('metadata', True)):
                    bridge = PhysicalBridge(self, capacity=2048)
                    e = huginn_tests.HuginnTimelineTests.executor(32, 2048, (8, 16, 32), bridge)
                    e.use_quiet_execution(mode)
                    c = ForestController(32, (8, 16), config=ForestConfig(5, prune_nodes=4,
                        min_confidence=floor, fast_prepare=fast, allocation=allocation,
                        event_accounting=True), loopfill=dict(suffix_budget=0))
                    result = Runtime(e, 3, 15, quiet_window=8 if mode else 1).run(
                        requests, c.make_policy, batch_policy=c)
                    runs.append((work(result), bridge.core_trace, bridge.coda_decode, c.diagnostics()['work']))
                    self.assertFalse(e.sequences or e.request_coda_groups)
                    self.assertEqual(sorted(e.free), list(range(2048)))
                    if mode:
                        self.assertGreater(result.coalesced_forwards, 0)
                        self.assertGreater(e.quiet_execution_snapshot()['core_forwards'], 0)
                self.assertEqual(runs[0], runs[1])
                self.assertEqual(runs[0], runs[2])
