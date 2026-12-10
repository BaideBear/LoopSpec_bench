from dataclasses import replace
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from scripts.probe_forest import ARMS
from test_recurrent_forest import prediction
from test_recurrent_runtime import OracleExecutor


class SteadyBudgetTests(TestCase):
    def test_each_constant_load_matches_its_declared_static_policy(self):
        for allocation in ('global', 'independent'):
            label = 'steady_rows' + ('local' if allocation == 'independent' else '') + '_ouro'
            _, options, fields = ARMS[label]
            config = ForestConfig(**fields)
            for batch in (1, 4, 8, 16, 32):
                dynamic = ForestController(4, (1, 2), config=config, loopfill=options)
                nodes, branching = dynamic._active_rule(batch)
                static = ForestController(4, (1, 2), config=replace(config, active_bands=(),
                    cells_per_request=nodes+1, prune_nodes=nodes, branching=branching,
                    suffix_max_active=None), loopfill=dict(options, suffix_budget=4 if batch<=8 else 0))
                # Identical prompts keep the load constant until simultaneous
                # completion. Heterogeneous draining is tested separately.
                requests = [Request(str(i), (1, 2, 1), 10) for i in range(batch)]
                traces = []
                for c in (dynamic, static):
                    executor = OracleExecutor(prediction)
                    result = Runtime(executor, batch, batch*17).run(requests, c.make_policy, batch_policy=c)
                    traces.append((executor.batches, {k:r.tokens for k,r in result.requests.items()}))
                    self.assertFalse(executor.nodes or executor.prompts)
                    if c is dynamic:
                        self.assertEqual({t['active'] for t in c.diagnostics()['load_control']['transitions']}, {batch})
                self.assertEqual(traces[0], traces[1], (label, batch))

    def test_live_arrivals_and_departures_preserve_full_target_outputs(self):
        requests = [Request(str(i), (i%5+1, 2), 5+i%7, arrival_tick=i//4) for i in range(20)]
        expected = Runtime(OracleExecutor(prediction), 20, 20).run(requests,
                    lambda r: GreedyPipeline(r, 4), continuous=True)
        for allocation in ('global', 'independent'):
            label = 'steady_rows' + ('local' if allocation == 'independent' else '') + '_ouro'
            _, options, fields = ARMS[label]
            c = ForestController(4, (1, 2), config=ForestConfig(**fields), loopfill=options)
            executor = OracleExecutor(prediction)
            result = Runtime(executor, 20, 340).run(requests, c.make_policy, batch_policy=c, continuous=True)
            self.assertEqual({k:r.tokens for k,r in result.requests.items()},
                             {k:r.tokens for k,r in expected.requests.items()})
            transitions = c.diagnostics()['load_control']['transitions']
            self.assertTrue(any(t['active'] > 8 for t in transitions))
            self.assertTrue(any(t['active'] <= 8 for t in transitions))
            self.assertTrue(any(t['suffix_enabled'] for t in transitions))
            self.assertTrue(any(not t['suffix_enabled'] for t in transitions))
            self.assertFalse(executor.nodes or executor.prompts)
