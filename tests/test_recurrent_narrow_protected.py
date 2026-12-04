from unittest import TestCase,skipUnless
from copy import deepcopy
import subprocess,sys,types
from bench.common import ROOT
from bench.recurrent.narrow_budget import NarrowBudgetController
from bench.recurrent.narrow_chain import NarrowSuffixChain
from bench.recurrent.runtime import Request,Runtime
from test_recurrent_runtime import OracleExecutor
from test_recurrent_narrow_chain import cycle
from test_recurrent_shadowcache import FlipOracle

try:
    import torch
except ImportError:
    torch=None


class ProtectedNarrowTests(TestCase):
    def test_hard_budget_preserves_the_actual_f28_producer(self):
        name='bench.recurrent._frozen_f28_budget';old=types.ModuleType(name);old.__package__='bench.recurrent'
        sys.modules[name]=old;self.addCleanup(sys.modules.pop,name,None)
        source=subprocess.check_output(['git','-C',str(ROOT),'show','f28b29a:bench/recurrent/narrow_budget.py'])
        exec(compile(source,'f28b29a:narrow_budget.py','exec'),old.__dict__)
        requests=[Request('a',tuple(range(7))*2,21),Request('b',(1,2,1,2),24)]
        for allocation in ('global','independent'):
            for factory in (FlipOracle,lambda:OracleExecutor(cycle)):
                runs=[]
                for kind in (old.NarrowBudgetController,NarrowBudgetController):
                    c=kind(4,1,allocation=allocation);e=factory()
                    result=Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c)
                    runs.append((e.batches,e.commits,e.discarded,{k:r.tokens for k,r in result.requests.items()},c.diagnostics()))
                self.assertEqual(runs[0][:4],runs[1][:4])
                self.assertEqual(runs[0][4],{k:runs[1][4][k] for k in runs[0][4]})

    def test_protected_unit_path_matches_unbudgeted_work_instead_of_stalling(self):
        requests=[Request('a',tuple(range(7))*3,36),Request('b',tuple(range(7))*2,32)]
        raw=OracleExecutor(cycle)
        Runtime(raw,2,10).run(requests,lambda r:NarrowSuffixChain(r,4,1))
        class UnitRanking(NarrowBudgetController):
            def plan(self,policies):
                for p in policies:
                    for n in p.frontier:p.weights[n.key]=1.
                return super().plan(policies)
        for allocation in ('global','independent'):
            c=UnitRanking(4,1,allocation=allocation,protect_prefix=True);e=OracleExecutor(cycle)
            Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c)
            self.assertEqual(e.batches,raw.batches)
            self.assertEqual(e.commits,raw.commits)
            self.assertGreater(c.expansion_passes,0)
            self.assertGreater(c.max_rows,6)
            self.assertEqual(c.invested_paused,0)
            self.assertEqual(c.unit_rank_paused,0)
            self.assertEqual(c.borrowing_passes,0,'Protecting own path is not cross-request borrowing')
            self.assertFalse(e.nodes or e.prompts)
        hard=NarrowBudgetController(4,1);e=OracleExecutor(cycle)
        Runtime(e,2,10).run(requests,hard.make_policy,batch_policy=hard)
        self.assertGreater(hard.unit_rank_paused,0)

    def test_global_and_equal_optional_controls_use_the_same_protection_envelope(self):
        for allocation in ('global','independent'):
            c=NarrowBudgetController(4,1,allocation=allocation,protect_prefix=True)
            policies=[c.make_policy(Request(str(i),tuple(range(7))*3,24)) for i in range(3)]
            for p,weight in zip(policies,(.99,.7,.1)):
                p.start(0)
                for n in p.frontier[1:]:p.weights[n.key]=weight
            groups=c.plan(tuple(policies))
            self.assertEqual(sum(map(len,groups)),9)
            self.assertEqual(list(map(len,groups)),[5,3,1] if allocation=='global' else [3,3,3])
            self.assertEqual(c.expansion_passes,0)
            self.assertEqual(c.borrowing_passes,1 if allocation=='global' else 0)
        c=NarrowBudgetController(4,1,protect_prefix=True)
        p=c.make_policy(Request('invested',tuple(range(7))*3,24));p.start(0)
        for n in p.frontier:
            n.completed=1
            p.weights[n.key]=.1
        group,=c.plan((p,))
        self.assertEqual(len(group),5,'Weak but already invested prefix must continue')
        self.assertEqual(c.invested_paused,0)

    @skipUnless(torch is not None,'Requires actual tensor/KV executor')
    def test_real_tensor_kv_and_dense_target_survive_expanded_protected_prefix(self):
        from bench.recurrent.ouro import OuroExecutor
        from test_recurrent_ouro import tiny_ouro,dense_recurrent
        threads=torch.get_num_threads();self.addCleanup(torch.set_num_threads,threads);torch.set_num_threads(1)
        model=tiny_ouro();requests=[Request('a',tuple(range(23))*2,13),Request('b',tuple(range(22,-1,-1))*2,11)]
        expected={}
        for r in requests:
            prefix=r.prompt
            for _ in range(r.max_new_tokens):
                with torch.inference_mode():
                    states,_=dense_recurrent(model,prefix,4);token=model.lm_head(states[-1][-1]).argmax().item()
                prefix+=token,
            expected[r.request_id]=prefix[len(r.prompt):]
        for allocation in ('global','independent'):
            c=NarrowBudgetController(4,1,allocation=allocation,protect_prefix=True);e=OuroExecutor(model,4,220)
            result=Runtime(e,2,10).run(requests,c.make_policy,batch_policy=c)
            self.assertEqual({k:r.tokens for k,r in result.requests.items()},expected)
            self.assertEqual(c.invested_paused,0)
            self.assertFalse(e.sequences)
            self.assertEqual(sorted(e.free),list(range(e.capacity)))

    def test_audit_exposes_expanded_cap_and_rejects_protected_work_loss(self):
        from bench.recurrent.benchmark import measure_fixed_arm
        from scripts.audit_forest_probe import audit_narrow_budget
        requests=[Request('a',tuple(range(7))*3,26),Request('b',tuple(range(7))*2,22)]
        for arm in ('chain_budget_protected_global3','chain_budget_protected_local3'):
            stats,_=measure_fixed_arm(Runtime(OracleExecutor(cycle),2,10),requests,None,arm,1,
                lambda:None,lambda:0,lambda:None,shared_ar_only=True)
            state=stats['narrow_budget'];audit_narrow_budget(state,stats,4,2)
            self.assertGreater(state['expansion_cells'],0)
            bad=deepcopy(state);bad['invested_paused']=1
            with self.assertRaisesRegex(ValueError,'Protected prefix'):audit_narrow_budget(bad,stats,4,2)
            bad=deepcopy(state);bad['trace'][0]['budget']-=1
            with self.assertRaisesRegex(ValueError,'trace hides'):audit_narrow_budget(bad,stats,4,2)
