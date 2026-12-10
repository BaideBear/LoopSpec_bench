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


class LoadControlTests(TestCase):
    def test_b1_matches_static_copy_capacity_in_every_physical_forward(self):
        request = Request('a', (2,3,1,2,3,1), 25)
        runs = []
        for label in ('lowload_n16q4', 'load_joint16', 'load_joint16local'):
            for mode in (None, 'metadata'):
                bridge = PhysicalBridge(self)
                e = huginn_tests.HuginnTimelineTests.executor(32,1024,(4,8,16,24,32),bridge)
                e.use_quiet_execution(mode)
                _, opts, cfg = ARMS[label]
                c = ForestController(32,(4,8),config=ForestConfig(**cfg),loopfill=opts)
                result = Runtime(e,1,17,quiet_window=8 if mode else 1).run(
                    [request],c.make_policy,batch_policy=c)
                d = c.diagnostics(); audit_load_control(d,1)
                if label.startswith('load_'):
                    self.assertEqual(d['load_control']['transitions'],[
                        dict(step=0,active=1,budget=16,suffix_enabled=True)])
                runs.append((work(result),bridge.core_trace,bridge.coda_decode,d['work'],d['suffix']))
                self.assertFalse(e.sequences or e.request_coda_groups)
                self.assertEqual(sorted(e.free),list(range(1024)))
        for run in runs[1:]: self.assertEqual(runs[0],run)

    def test_live_arrivals_and_tails_toggle_without_changing_target_commits(self):
        requests = [Request('a',(1,2,1,2),41), Request('b',(2,3),28,arrival_tick=3),
                    Request('c',(3,4),9,arrival_tick=7),
                    Request('d',(3,4),10,arrival_tick=8,eos_ids=frozenset((9,)))]
        reference = Runtime(OracleExecutor(prediction),3,3).run(
            requests,lambda r:GreedyPipeline(r,4),continuous=True)
        expected = {k:r.tokens for k,r in reference.requests.items()}
        for allocation in ('global','independent'):
            for window in (1,8):
                continuous = window == 1
                inputs = requests if continuous else [replace(r,arrival_tick=0) for r in requests[:3]]
                e = OracleExecutor(prediction)
                c = ForestController(4,(1,2),config=ForestConfig(4,prune_nodes=3,
                    minimum_candidates=16,suffix_max_active=2,allocation=allocation,
                    fast_prepare=True,event_accounting=True),loopfill=dict(suffix_budget=4,indexed=True))
                result = Runtime(e,3,19,quiet_window=window).run(
                    inputs,c.make_policy,batch_policy=c,continuous=continuous)
                self.assertEqual({k:r.tokens for k,r in result.requests.items()},
                                 {r.request_id:expected[r.request_id] for r in inputs})
                d = c.diagnostics(); audit_load_control(d,3)
                active = [x['active'] for x in d['load_control']['transitions']]
                self.assertIn(3,active); self.assertEqual(active[0],1 if continuous else 3)
                self.assertEqual(active[-1],1)
                self.assertTrue(any(a>b for a,b in zip(active,active[1:])))
                if continuous:self.assertTrue(any(a<b for a,b in zip(active,active[1:])))
                for s in d['suffix'].values():
                    self.assertEqual(s['executed'],s['committed']+s['discarded'])
                    self.assertEqual(s['outstanding'],0)
                self.assertLessEqual(result.max_width,19)
                self.assertFalse(e.nodes or e.prompts)
                for kind in ('budget','enabled','duration','active'):
                    bad = deepcopy(d)
                    if kind=='budget': bad['load_control']['transitions'][0]['budget']+=1
                    elif kind=='enabled': bad['load_control']['transitions'][0]['suffix_enabled']=not bad['load_control']['transitions'][0]['suffix_enabled']
                    elif kind=='active': bad['load_control']['transitions'][0]['active']=4
                    else: bad['load_control']['suffix_enabled_prepares']+=1
                    with self.assertRaisesRegex(ValueError,'Load control'):audit_load_control(bad,3)

    def test_disabled_lookup_still_accounts_retained_copy_work(self):
        c = ForestController(32,(8,16,24),config=ForestConfig(4,prune_nodes=3,
            minimum_candidates=16,suffix_max_active=2,event_accounting=True),
            loopfill=dict(suffix_budget=4,indexed=True))
        policies = [c.make_policy(Request(str(i),(1,2,1,2),30)) for i in range(3)]
        for p in policies:p.start(1)
        self.assertTrue(all(p.suffix_counts['queries']==0 for p in policies))
        c.prepare(policies[:1]); c.plan(policies[:1])
        first = policies[0]; self.assertGreater(first.suffix_counts['created'],0)
        before = first.suffix_counts['queries']
        c.prepare(policies)
        self.assertEqual(first.suffix_counts['queries'],before)
        self.assertTrue(all(p.suffix_budget==0 for p in policies))
        self.assertTrue(any(first._suffix_origin(n) for n in first.nodes.values()))
        first.step_quiet(first.plan(),2)
        self.assertGreater(first.suffix_counts['executed'],0)

    def test_equal_quota_remainder_cannot_be_hidden_inside_a_quiet_window(self):
        for step in range(3):
            c = ForestController(32,(8,16,24),config=ForestConfig(2,prune_nodes=1,
                minimum_candidates=10,allocation='independent',fast_prepare=True),loopfill=dict(suffix_budget=0))
            c.steps=step
            ps=[c.make_policy(Request(str(i),(1,),30)) for i in range(3)]
            expected=[3+((i-step)%3<1) for i in range(3)]
            for p,n in zip(ps,expected):
                p.start(1)
                for token in range(2,2+n):p._new(token,p.nodes[p.root],.8)
            c.prepare(ps); groups=tuple(p.plan() for p in ps)
            self.assertEqual([len(p.nodes)-1 for p in ps],expected)
            self.assertEqual(sum(expected),10)
            self.assertEqual(c.quiet_horizon(ps,groups,8),1)

    def test_configuration_rejects_ambiguous_or_invalid_modes(self):
        base=dict(cells_per_request=4,prune_nodes=3)
        for change in (dict(minimum_candidates=True),dict(minimum_candidates=-1),
                       dict(suffix_max_active=0),dict(suffix_max_active=True),
                       dict(minimum_candidates=16,budget_scope='capacity'),
                       dict(minimum_candidates=16,reserve_root_draft=True)):
            with self.assertRaises(ValueError):ForestConfig(**base,**change)
