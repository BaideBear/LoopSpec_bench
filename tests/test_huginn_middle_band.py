from unittest import TestCase
from bench.recurrent.forest import ForestConfig,ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request,Runtime
from scripts.probe_forest import ARMS
from test_recurrent_forest_depth_feedback import DepthOracle


def run(label,requests,batch):
    _,options,config=ARMS[label]
    c=ForestController(32,(4,8),config=ForestConfig(**config),loopfill=options,batch_capacity=batch)
    e=DepthOracle(batch*49);r=Runtime(e,batch,batch*49,quiet_window=8).run(requests,c.make_policy,batch_policy=c)
    return e,r,c


class MiddleBandTests(TestCase):
    def test_low_load_keeps_the_accepted_n16_physical_path(self):
        for batch in (1,2,4):
            requests=[Request(str(i),(1+i%3,2,1),4+i%4) for i in range(batch)]
            runs=[run(label,requests,batch) for label in ('load_single16_copy8_quiet_metadata','load_single16_middle12_copy8_quiet_metadata')]
            e,r,c=runs[0];a,s,d=runs[1]
            self.assertEqual((e.batches,e.commits,e.discarded),(a.batches,a.commits,a.discarded))
            self.assertEqual({k:v.tokens for k,v in r.requests.items()},{k:v.tokens for k,v in s.requests.items()})
            self.assertEqual(c.diagnostics()['work'],d.diagnostics()['work'])
            self.assertEqual(c.diagnostics()['suffix'],d.diagnostics()['suffix'])

    def test_medium_and_high_activity_match_their_predeclared_physical_controls(self):
        for batch,control,minimum in ((5,'lowload_n12q4_quiet_metadata',5),(8,'lowload_n12q4_quiet_metadata',5),
                                      (16,'load_single16_copy8_quiet_metadata',9),(32,'load_single16_copy8_quiet_metadata',9),(64,'load_single16_copy8_quiet_metadata',9)):
            requests=[Request(str(i),(1+i%3,2,1),3+i%7) for i in range(batch)]
            actual=run('load_single16_middle12_copy8_quiet_metadata',requests,batch)
            expected=run(control,requests,batch)
            def prefix(e):return [b for b in e.batches if len({l.key[0] for l in b})>=minimum]
            self.assertTrue(prefix(actual[0]));self.assertEqual(prefix(actual[0]),prefix(expected[0]))

    def test_real_load_transitions_keep_exact_tokens_and_change_only_candidate_budget(self):
        requests=[Request(str(i),(1+i%3,2,1,2),3+i%7) for i in range(16)]
        e,r,c=run('load_single16_middle12_copy8_quiet_metadata',requests,16)
        gold=Runtime(DepthOracle(16),16,16).run(requests,lambda r:GreedyPipeline(r,32))
        self.assertEqual({k:v.tokens for k,v in r.requests.items()},{k:v.tokens for k,v in gold.requests.items()})
        transitions=c.diagnostics()['load_control']['transitions']
        self.assertTrue(any(e['active']>8 for e in transitions))
        self.assertTrue(any(4<e['active']<=8 for e in transitions))
        self.assertTrue(any(e['active']<=4 for e in transitions))
        for state in transitions:
            active=state['active'];nodes=16 if active<=4 else 12 if active<=8 else 3
            self.assertEqual(state['budget'],active*nodes)
            self.assertEqual(state['suffix_enabled'],active<=8)
        self.assertFalse(e.nodes or e.prompts)
