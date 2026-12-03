from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from scripts.audit_forest_probe import audit_load_control
from scripts.probe_forest import ARMS
from test_recurrent_quiet import work
from test_recurrent_quiet_execution import PhysicalBridge
import test_recurrent_sglang_huginn as huginn_tests
from test_recurrent_runtime import OracleExecutor
from test_recurrent_forest import prediction


class ActiveBandTests(TestCase):
    def test_constant_load_matches_static_policy_in_every_physical_call(self):
        for batch,static in ((1,'lowload_n16q4'),(2,'lowdepth_lateall'),(5,'lowload_n3q0')):
            requests=[Request(str(i),(2,3,1,2,3,1),16) for i in range(batch)]
            runs=[]
            for label in (static,'load_bands16'):
                for mode in (None,'metadata'):
                    bridge=PhysicalBridge(self,capacity=2048)
                    e=huginn_tests.HuginnTimelineTests.executor(32,2048,(4,8,16,24,32),bridge)
                    e.use_quiet_execution(mode)
                    _,opts,cfg=ARMS[label]
                    c=ForestController(32,(4,8),config=ForestConfig(**cfg),loopfill=opts)
                    result=Runtime(e,batch,17*batch,quiet_window=8 if mode else 1).run(requests,c.make_policy,batch_policy=c)
                    d=c.diagnostics();audit_load_control(d,batch)
                    runs.append((work(result),bridge.core_trace,bridge.coda_decode,d['work'],d['suffix']))
                    self.assertFalse(e.sequences or e.request_coda_groups)
                    self.assertEqual(sorted(e.free),list(range(2048)))
            for actual in runs[1:]:self.assertEqual(runs[0],actual,(batch,static))

    def test_new_arrivals_and_tail_change_budget_branching_and_copy_together(self):
        requests=[Request(str(i),(1,2,1,2),70-9*i,arrival_tick=2*i) for i in range(5)]
        reference=Runtime(OracleExecutor(prediction),5,5).run(requests,lambda r:GreedyPipeline(r,4),continuous=True)
        expected={k:r.tokens for k,r in reference.requests.items()}
        for allocation in ('global','independent'):
            _,opts,cfg=ARMS['load_bands16']
            cfg=dict(cfg,readout_depths=(1,2,3),share_readout_cache=False,allocation=allocation)
            c=ForestController(4,(1,2),config=ForestConfig(**cfg),loopfill=opts)
            e=OracleExecutor(prediction)
            result=Runtime(e,5,85).run(requests,c.make_policy,batch_policy=c,continuous=True)
            self.assertEqual({k:r.tokens for k,r in result.requests.items()},expected)
            d=c.diagnostics();audit_load_control(d,5)
            seen={x['active'] for x in d['load_control']['transitions']}
            self.assertTrue({1,2,4,5}<=seen)
            for x in d['load_control']['transitions']:
                a=x['active'];self.assertEqual(x['budget'],a*(16 if a<=4 else 3))
                self.assertEqual(x['branching'],'all' if 2<=a<=4 else 'single')
                self.assertEqual(x['suffix_enabled'],a<=4)
            self.assertTrue(all(x['executed']==x['committed']+x['discarded'] and not x['outstanding'] for x in d['suffix'].values()))
            self.assertFalse(e.nodes or e.prompts)
            for field in ('budget','branching'):
                bad=deepcopy(d);bad['load_control']['transitions'][0][field]=99 if field=='budget' else 'all'
                with self.assertRaisesRegex(ValueError,'Load control'):audit_load_control(bad,5)

    def test_invalid_or_incompatible_bands_fail_before_execution(self):
        base=ForestConfig(**ARMS['load_bands16'][2])
        for bands in (((4,16,'all'),(1,16,'single')),((1,True,'all'),),((1,16,'maybe'),),((1,16,'all'),(1,3,'single'))):
            with self.assertRaises(ValueError):replace(base,active_bands=bands)
        for change in (dict(budget_scope='capacity'),dict(reserve_local_budget=True),dict(branching='all'),
                       dict(winner_only_feedback=True),dict(skip_feedback_confidence=.8)):
            with self.assertRaises(ValueError):replace(base,**change)
