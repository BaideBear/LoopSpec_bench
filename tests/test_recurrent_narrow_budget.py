from unittest import TestCase, skipUnless
from copy import deepcopy
import subprocess,sys,types
from math import exp
from bench.common import ROOT

from bench.recurrent.narrow_budget import NarrowBudgetController, FeedbackNarrowChain
from bench.recurrent.narrow_chain import NarrowSuffixChain, narrow_diagnostics
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout,Request,Runtime
from test_recurrent_runtime import OracleExecutor
from test_recurrent_narrow_chain import cycle
from test_recurrent_shadowcache import FlipOracle
from scripts.audit_forest_probe import audit_narrow_budget

try:
    import torch
except ImportError:
    torch=None


class NarrowBudgetTests(TestCase):
    def test_unbudgeted_arms_preserve_actual_previous_producer_physical_trace(self):
        source=subprocess.check_output(['git','-C',str(ROOT),'show','3513024:bench/recurrent/narrow_chain.py'])
        name='bench.recurrent._producer_351_narrow';old=types.ModuleType(name);old.__package__='bench.recurrent'
        sys.modules[name]=old;self.addCleanup(sys.modules.pop,name,None)
        exec(compile(source,'3513024:narrow_chain.py','exec'),old.__dict__)
        requests=[Request('a',tuple(range(7))*2,21),Request('b',(1,2,1,2),18)]
        for lookahead in (0,4):
            snapshots=[]
            for policy_type,diagnose in ((old.NarrowSuffixChain,old.narrow_diagnostics),(NarrowSuffixChain,narrow_diagnostics)):
                policies={r.request_id:policy_type(r,4,1,lookahead=lookahead) for r in requests}
                e=OracleExecutor(cycle);result=Runtime(e,2,10).run(requests,lambda r:policies[r.request_id])
                snapshots.append((e.batches,e.commits,e.discarded,{k:r.tokens for k,r in result.requests.items()},diagnose(list(policies.values()))))
            self.assertEqual(snapshots[0],snapshots[1])

    def test_weak_draft_flip_reduces_edge_rank_then_agreement_restores_it(self):
        p=FeedbackNarrowChain(Request('a',tuple(range(7))*3,24),4,1);p.start(0)
        old_child=p.frontier[1].key
        lanes=p.plan();readouts={l.key:Readout((l.token+1)%7,advantage=0.) for l in lanes if l.readout}
        readouts[p.frontier[0].key]=Readout(2,advantage=.05)
        p.step(lanes,readouts)
        self.assertEqual(p.frontier[1].key,old_child)
        self.assertAlmostEqual(p.weights[old_child],exp(-.05))
        self.assertGreater(p.feedback_disagreements,0)
        lanes=p.plan();readouts={l.key:Readout((l.token+1)%7,advantage=0.) for l in lanes if l.readout}
        p.step(lanes,readouts)
        self.assertEqual(p.weights[old_child],1.)
        self.assertTrue(all(l.topk==0 for l in lanes))

    def test_global_shifts_cells_while_local_control_keeps_same_total_budget(self):
        for allocation in ('global','independent'):
            c=NarrowBudgetController(4,1,allocation=allocation)
            policies=[c.make_policy(Request(str(i),tuple(range(7))*3,24)) for i in range(2)]
            for p in policies:p.start(0)
            self.assertEqual([len(p.frontier) for p in policies],[5,5])
            for n in policies[1].frontier[1:]:policies[1].weights[n.key]=.1
            groups=c.plan(tuple(policies));counts=list(map(len,groups))
            self.assertEqual(sum(counts),6)
            if allocation=='global':
                self.assertEqual(counts,[5,1])
                self.assertEqual(c.borrowing_passes,1)
            else:
                self.assertEqual(counts,[3,3])
                self.assertEqual(c.borrowing_passes,0)
            self.assertEqual(c.selected_cells+c.paused_node_steps,c.candidate_cells)

    def test_paused_and_resumed_nodes_keep_depth_and_full_ar_output(self):
        requests=[Request('a',tuple(range(7))*3,37),Request('b',tuple(range(7))*2,28)]
        class ChangingConfidence(NarrowBudgetController):
            def plan(self,policies):
                if self.steps==1:
                    # Simulate a weak cross-depth disagreement after the
                    # first loop, while retaining the same token ancestry.
                    policies[0].weights[policies[0].frontier[1].key]=.9
                return super().plan(policies)
        c=ChangingConfidence(4,1);e=OracleExecutor(cycle)
        result=Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c)
        for r in requests:
            ar=Runtime(OracleExecutor(cycle),1,1).run([r],lambda r:GreedyPipeline(r,4))
            self.assertEqual(result.requests[r.request_id].tokens,ar.requests[r.request_id].tokens)
        d=c.diagnostics()
        self.assertGreater(d['paused_node_steps'],0)
        self.assertGreater(d['resumed_nodes'],0)
        self.assertGreater(d['resume_progress'],0)
        seen={};resumed_partial=0
        for tick,batch in enumerate(e.batches):
            for lane in batch:
                if lane.key in seen:
                    previous,loop=seen[lane.key]
                    self.assertEqual(lane.loop,loop+1)
                    resumed_partial+=tick>previous+1 and lane.loop>0
                seen[lane.key]=tick,lane.loop
        self.assertGreater(resumed_partial,0)
        self.assertEqual(d['selected_cells'],sum(len(b) for b in e.batches))
        self.assertTrue(all(len(b)<=6 for b in e.batches))
        self.assertFalse(e.nodes or e.prompts)

    def test_feedback_rejections_eos_and_arrivals_are_exact(self):
        requests=[Request('a',(1,2,1,2,1,2),21),Request('b',(4,5,4,5),25,frozenset({29})),
                  Request('later',(6,7,6,7),15,arrival_tick=7)]
        for allocation in ('global','independent'):
            c=NarrowBudgetController(4,1,allocation=allocation);e=FlipOracle()
            result=Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c,continuous=True)
            for r in requests:
                copy=Request(r.request_id,r.prompt,r.max_new_tokens,r.eos_ids)
                ar=Runtime(OracleExecutor(),1,1).run([copy],lambda r:GreedyPipeline(r,4))
                self.assertEqual(result.requests[r.request_id].tokens,ar.requests[r.request_id].tokens)
            self.assertGreater(c.diagnostics()['feedback_agreements'],0)
            self.assertFalse(e.nodes or e.prompts)

    @skipUnless(torch is not None,'Requires actual hidden/KV state')
    def test_actual_tensor_kv_remains_correct_when_equal_age_descendants_pause(self):
        from bench.recurrent.ouro import OuroExecutor
        from test_recurrent_ouro import tiny_ouro,dense_recurrent
        threads=torch.get_num_threads();self.addCleanup(torch.set_num_threads,threads);torch.set_num_threads(1)
        model=tiny_ouro();requests=[Request('a',tuple(range(23))*2,17),Request('b',tuple(range(22,-1,-1))*2,15)]
        for allocation in ('global','independent'):
            c=NarrowBudgetController(4,1,allocation=allocation);e=OuroExecutor(model,4,230)
            result=Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c)
            for r in requests:
                prefix=r.prompt
                for _ in range(r.max_new_tokens):
                    with torch.inference_mode():
                        states,_=dense_recurrent(model,prefix,4);token=model.lm_head(states[-1][-1]).argmax().item()
                    prefix+=token,
                self.assertEqual(result.requests[r.request_id].tokens,prefix[len(r.prompt):])
            self.assertGreater(c.paused_node_steps,0)
            self.assertFalse(e.sequences)
            self.assertEqual(sorted(e.free),list(range(e.capacity)))

    def test_benchmark_audits_reserved_roots_and_rejects_missing_parent_witness(self):
        from bench.recurrent.benchmark import measure_fixed_arm
        requests=[Request('a',tuple(range(7))*2,17),Request('b',tuple(range(7))*2,19)]
        for arm in ('chain_budget_global3','chain_budget_local3'):
            stats,_=measure_fixed_arm(Runtime(OracleExecutor(cycle),2,10),requests,None,arm,1,
                lambda:None,lambda:0,lambda:None,shared_ar_only=True)
            state=stats['narrow_budget'];audit_narrow_budget(state,stats,4,2)
            bad=deepcopy(state);bad['root_cells']-=1
            with self.assertRaisesRegex(ValueError,'conservation'):audit_narrow_budget(bad,stats,4,2)
            bad=deepcopy(state)
            witness=next(w for e in bad['trace'] for w in e['witnesses'] if not w['exact_root'])
            witness.update(parent_completed=0,parent_selected=False,loop=1)
            with self.assertRaisesRegex(ValueError,'parent KV'):audit_narrow_budget(bad,stats,4,2)
