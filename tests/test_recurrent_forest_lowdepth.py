"""Early/late draft factor with shared target verification and physical oracle."""
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from scripts.probe_forest import ARMS, LOW_LOAD_DEPTH_ARMS
from test_recurrent_quiet import work
from test_recurrent_quiet_execution import PhysicalBridge
import test_recurrent_sglang_huginn as huginn_tests


class LowDepthTests(TestCase):
    def test_only_readout_depth_and_branching_change(self):
        base = ARMS['lowload_n16q4']
        for label, depths, branching in (
            ('lowdepth_lateall', (8,16,24), 'all'),
            ('lowdepth_earlysingle', (4,8), 'single'),
            ('lowdepth_earlyall', (4,8), 'all'),
        ):
            actual = ARMS[label]
            self.assertEqual(actual[:2], base[:2])
            self.assertEqual(actual[2], dict(base[2],readout_depths=depths,branching=branching))

    def test_full_depth_commits_and_every_physical_call_match_without_quiet(self):
        requests = [Request('a',(2,3,1,2,3,1),25),Request('b',(5,6),18),
                    Request('c',(2,3),14,eos_ids=frozenset((5,)))]
        def executor():
            bridge = PhysicalBridge(self)
            return bridge,huginn_tests.HuginnTimelineTests.executor(32,1024,(4,8,16,24,32),bridge)
        _,e = executor()
        target = Runtime(e,3,3).run(requests,lambda r:GreedyPipeline(r,32))
        expected = {k:r.tokens for k,r in target.requests.items()}
        for label in LOW_LOAD_DEPTH_ARMS:
            runs = []
            for mode in (None,'metadata'):
                bridge,e = executor();e.use_quiet_execution(mode)
                _,options,cfg = ARMS[label]
                c = ForestController(32,(4,8),config=ForestConfig(**cfg),loopfill=options)
                result = Runtime(e,3,51,quiet_window=4 if mode else 1).run(requests,c.make_policy,batch_policy=c)
                self.assertEqual({k:r.tokens for k,r in result.requests.items()},expected,label)
                d = c.diagnostics()
                self.assertTrue(all(x['kept']<=x['budget'] for x in d['pruning']['trace']))
                self.assertTrue(all(x['outstanding']==0 and x['executed']==x['committed']+x['discarded']
                                    for x in d['suffix'].values()))
                runs.append((work(result),bridge.core_trace,bridge.coda_decode,d['work'],d['suffix']))
                self.assertFalse(e.sequences or e.request_coda_groups)
                self.assertEqual(sorted(e.free),list(range(1024)))
            self.assertEqual(runs[0],runs[1],label)
