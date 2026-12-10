from copy import deepcopy
from unittest import TestCase,skipUnless

from bench.recurrent.narrow_admission import AdmissionChain,NarrowAdmissionController
from bench.recurrent.loopcache import LoopCacheDynamic
from bench.recurrent.runtime import Request,Runtime
from bench.recurrent.policies import GreedyPipeline
from scripts.audit_forest_probe import audit_narrow_admission
from test_recurrent_runtime import OracleExecutor
from test_recurrent_narrow_chain import cycle
from test_recurrent_shadowcache import FlipOracle

try:import torch
except ImportError:torch=None


class AdmissionTests(TestCase):
    def test_global_borrows_only_new_work_and_equal_control_keeps_same_envelope(self):
        for allocation,expected in [('global',[3,0,0]),('independent',[1,1,1])]:
            c=NarrowAdmissionController(4,1,allocation=allocation)
            policies=[c.make_policy(Request(str(i),(1,2),20)) for i in range(3)]
            original=[]
            for i,p in enumerate(policies):
                p.start(3);p.frontier.append(p._birth(4,p.frontier[0]))
                p.frontier[0].completed=2;p.frontier[1].completed=1
                original.extend(n.key for n in p.frontier)
                scores=(.99,.98,.97) if i==0 else (.2,.1,.05)
                p.propose=lambda scores=scores:tuple((5+j,.7,s) for j,s in enumerate(scores))
            c.prepare(policies);groups=c.plan(policies)
            self.assertEqual([len(g)-2 for g in groups],expected)
            self.assertTrue(set(original).issubset({l.key for g in groups for l in g}))
            self.assertEqual(sum(map(len,groups)),9)
            self.assertEqual(c.borrowing_passes,allocation=='global')
            self.assertTrue(all(n.completed==loop for p in policies for n,loop in zip(p.frontier[:2],(2,1))))

    def test_no_admitted_candidates_physically_matches_method1_without_any_pause(self):
        class EmptyChain(AdmissionChain):
            def propose(self):return ()
        class EmptyAdmission(NarrowAdmissionController):
            def make_policy(self,r):
                p=EmptyChain(r,self.depth,self.draft_depth);self.policies.append(p);return p
        for draft in (1,2):
            requests=[Request(str(i),(1,i+3),19-i%3) for i in range(8)]
            baseline,actual=FlipOracle(),FlipOracle();c=EmptyAdmission(4,draft)
            expected=Runtime(baseline,8,40).run(requests,lambda r:LoopCacheDynamic(r,4,draft))
            got=Runtime(actual,8,40).run(requests,c.make_policy,batch_policy=c)
            self.assertEqual(baseline.batches,actual.batches)
            self.assertEqual(baseline.commits,actual.commits)
            self.assertEqual(baseline.discarded,actual.discarded)
            self.assertEqual({k:r.tokens for k,r in expected.requests.items()},{k:r.tokens for k,r in got.requests.items()})
            self.assertEqual(c.admitted_nodes,0)

    def test_cascades_feedback_and_every_invested_node_advances_each_tick(self):
        requests=[Request('a',tuple(range(7))*3,37),Request('b',tuple(range(7))*2,28)]
        for allocation in ('global','independent'):
            e=OracleExecutor(cycle);c=NarrowAdmissionController(4,1,allocation=allocation)
            got=Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c)
            for r in requests:
                ar=Runtime(OracleExecutor(cycle),1,1).run([r],lambda r:GreedyPipeline(r,4))
                self.assertEqual(got.requests[r.request_id].tokens,ar.requests[r.request_id].tokens)
            seen={}
            for tick,batch in enumerate(e.batches):
                for lane in batch:
                    if lane.key in seen:self.assertEqual((tick,lane.loop),(seen[lane.key][0]+1,seen[lane.key][1]+1))
                    seen[lane.key]=tick,lane.loop
            self.assertGreater(c.admitted_nodes,0)
            self.assertGreater(sum(p.cascade_extra_commits for p in c.policies),0)
            self.assertGreater(sum(p.feedback_agreements for p in c.policies),0)
            self.assertEqual(c.selected_cells,sum(map(len,e.batches)))
            self.assertEqual(c.selected_cells,c.existing_cells+c.admitted_nodes)
            self.assertFalse(e.nodes or e.prompts)

    def test_carry_above_nominal_cap_is_never_paused_or_called_borrowing(self):
        c=NarrowAdmissionController(4,1);policies=[c.make_policy(Request(str(i),(1,2),20)) for i in range(2)]
        for p in policies:
            p.start(3)
            for j in range(4):p.frontier.append(p._birth(j,p.frontier[-1]))
            p.propose=lambda:self.fail('No query should run when existing nodes exhaust the envelope')
        c.prepare(policies);self.assertEqual(sum(map(len,c.plan(policies))),10)
        self.assertEqual((c.expansion_passes,c.expansion_cells,c.borrowing_passes,c.admitted_nodes),(1,4,0,0))

    def test_real_rejections_eos_and_continuous_arrivals_match_exact_target(self):
        requests=[Request('a',(1,2,1,2)*3,21),Request('b',(4,5)*4,25,frozenset({29})),Request('later',(6,7)*4,15,arrival_tick=7)]
        for allocation in ('global','independent'):
            c=NarrowAdmissionController(4,1,allocation=allocation);e=FlipOracle()
            got=Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c,continuous=True)
            for r in requests:
                copy=Request(r.request_id,r.prompt,r.max_new_tokens,r.eos_ids)
                ar=Runtime(OracleExecutor(),1,1).run([copy],lambda r:GreedyPipeline(r,4))
                self.assertEqual(got.requests[r.request_id].tokens,ar.requests[r.request_id].tokens)
            self.assertFalse(e.nodes or e.prompts)

    @skipUnless(torch is not None,'Requires actual hidden/KV state')
    def test_actual_tensor_kv_and_full_depth_commits_match_dense_target(self):
        from bench.recurrent.ouro import OuroExecutor
        from test_recurrent_ouro import tiny_ouro,dense_recurrent
        threads=torch.get_num_threads();self.addCleanup(torch.set_num_threads,threads);torch.set_num_threads(1)
        model=tiny_ouro();requests=[Request('a',tuple(range(23))*2,17),Request('b',tuple(range(22,-1,-1))*2,15)]
        for allocation in ('global','independent'):
            c=NarrowAdmissionController(4,1,allocation=allocation);e=OuroExecutor(model,4,230)
            got=Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c)
            for r in requests:
                prefix=r.prompt
                for _ in range(r.max_new_tokens):
                    with torch.inference_mode():
                        states,_=dense_recurrent(model,prefix,4);token=model.lm_head(states[-1][-1]).argmax().item()
                    prefix+=token,
                self.assertEqual(got.requests[r.request_id].tokens,prefix[len(r.prompt):])
            self.assertGreater(c.admitted_nodes,0);self.assertFalse(e.sequences)
            self.assertEqual(sorted(e.free),list(range(e.capacity)))

    def test_benchmark_audits_actual_rows_and_rejects_hidden_carry_and_bad_ranking(self):
        from bench.recurrent.benchmark import measure_fixed_arm
        requests=[Request('a',tuple(range(7))*2,17),Request('b',tuple(range(7))*2,19)]
        for arm in ('chain_admit_global3','chain_admit_local3'):
            stats,_=measure_fixed_arm(Runtime(OracleExecutor(cycle),2,10),requests,None,arm,1,
                lambda:None,lambda:0,lambda:None,shared_ar_only=True)
            d=stats['narrow_admission'];chain=stats['narrow_chain'];audit_narrow_admission(d,stats,chain,4,2)
            bad=deepcopy(d);bad['existing_cells']-=1
            with self.assertRaisesRegex(ValueError,'conservation'):audit_narrow_admission(bad,stats,chain,4,2)
            bad=deepcopy(d);bad['trace'][0]['all_existing_advanced']=False
            with self.assertRaisesRegex(ValueError,'lost existing'):audit_narrow_admission(bad,stats,chain,4,2)
            if arm=='chain_admit_global3':
                bad=deepcopy(d)
                e=next(e for e in bad['trace'] if e['proposed']>e['admitted']>0)
                rid=next(k for k,v in e['per_request'].items() if v['admitted'])
                self.assertTrue(any(v['proposals']>v['admitted'] and k!=rid for k,v in e['per_request'].items()))
                e['per_request'][rid]['scores']=[0.]*e['per_request'][rid]['proposals']
                with self.assertRaisesRegex(ValueError,'highest causal confidence'):audit_narrow_admission(bad,stats,chain,4,2)
