from unittest import TestCase
from bench.recurrent.forest import ForestConfig,ForestController
from bench.recurrent.runtime import Request,Runtime
from scripts.probe_forest import ARMS
from test_recurrent_forest_depth_feedback import DepthOracle
from test_recurrent_runtime import OracleExecutor
from bench.recurrent.policies import GreedyPipeline


def run(label,requests,batch):
    _,options,cfg=ARMS[label]
    c=ForestController(32,(4,8),config=ForestConfig(**cfg),loopfill=options,batch_capacity=batch)
    e=DepthOracle(batch*49)
    result=Runtime(e,batch,batch*49,quiet_window=8).run(requests,c.make_policy,batch_policy=c)
    return e.batches,e.commits,e.discarded,{k:r.tokens for k,r in result.requests.items()},c.diagnostics()


class HuginnSingleBandTests(TestCase):
    def test_low_batch_matches_the_controlled_n16q4_primitive(self):
        for batch in (1,2,4,8):
            requests=[Request(str(i),(1+i%3,2,1),6) for i in range(batch)]
            actual=run('load_single16_copy8_quiet_metadata',requests,batch)
            expected=run('lowload_n16q4_quiet_metadata',requests,batch)
            self.assertEqual(actual[:4],expected[:4])
            self.assertEqual(actual[4]['work'],expected[4]['work'])
            self.assertEqual(actual[4]['suffix'],expected[4]['suffix'])
            self.assertGreater(actual[4]['load_control']['suffix_enabled_prepares'],0)

    def test_historical_high_batch_keeps_existing_n3q0_physical_path(self):
        for batch in (16,32,64):
            requests=[Request(str(i),(1,2,1),6) for i in range(batch)]
            actual=run('load_single16_copy8_quiet_metadata',requests,batch)
            expected=run('load_joint16_quiet_metadata',requests,batch)
            self.assertEqual(actual[:4],expected[:4])
            self.assertEqual(actual[4]['work'],expected[4]['work'])
            self.assertEqual(actual[4]['load_control']['suffix_enabled_prepares'],0)

    def test_live_batch_transition_enables_suffix_without_changing_exact_outputs(self):
        requests=[Request(str(i),(1+i%3,2,1,2),3+i%7) for i in range(16)]
        actual=run('load_single16_copy8_quiet_metadata',requests,16)
        expected=Runtime(OracleExecutor(),16,16).run(requests,lambda r:GreedyPipeline(r,32))
        self.assertEqual(actual[3],{k:r.tokens for k,r in expected.requests.items()})
        transitions=actual[4]['load_control']['transitions']
        self.assertTrue(any(e['active']>8 and not e['suffix_enabled'] for e in transitions))
        self.assertTrue(any(e['active']<=8 and e['suffix_enabled'] for e in transitions))
