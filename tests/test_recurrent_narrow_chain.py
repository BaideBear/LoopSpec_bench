from unittest import TestCase, skipUnless
from copy import deepcopy

from bench.recurrent.loopcache import LoopCacheDynamic
from bench.recurrent.narrow_chain import NarrowSuffixChain, narrow_diagnostics
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor
from test_recurrent_shadowcache import FlipOracle
from scripts.audit_forest_probe import audit_narrow_chain

try:
    import torch
except ImportError:
    torch = None


def cycle(prefix, kind):
    return Readout((prefix[-1]+1)%7, advantage=.3)


class NarrowChainTests(TestCase):
    def test_disabled_suffix_physically_matches_m1(self):
        for draft in (1,2):
            for batch in (1,3,32):
                requests=[Request(str(i),(1,i+3),17-i%4) for i in range(batch)]
                baseline,actual=FlipOracle(),FlipOracle()
                expected=Runtime(baseline,batch,batch*5).run(requests,lambda r:LoopCacheDynamic(r,4,draft))
                got=Runtime(actual,batch,batch*5).run(requests,lambda r:NarrowSuffixChain(r,4,draft,lookahead=0))
                self.assertEqual(baseline.batches,actual.batches)
                self.assertEqual(baseline.commits,actual.commits)
                self.assertEqual(baseline.discarded,actual.discarded)
                self.assertEqual({k:r.tokens for k,r in expected.requests.items()},
                                 {k:r.tokens for k,r in got.requests.items()})
                self.assertFalse(actual.nodes or actual.prompts)

    def test_same_pass_target_cascade_commits_only_matching_ancestry(self):
        request=Request('cycle',tuple(range(7))*3,28)
        executor=OracleExecutor(cycle);policy=NarrowSuffixChain(request,4,1)
        result=Runtime(executor,1,5).run([request],lambda r:policy)
        expected=Runtime(OracleExecutor(cycle),1,1).run([request],lambda r:GreedyPipeline(r,4))
        self.assertEqual(result.requests['cycle'].tokens,expected.requests['cycle'].tokens)
        self.assertGreater(policy.seeded_nodes,0)
        self.assertGreater(policy.cascade_extra_commits,0)
        self.assertGreater(policy.max_commit_burst,1)
        self.assertLess(result.forwards,expected.forwards)
        self.assertTrue(any(len(keys)>1 for keys in executor.commits))
        self.assertFalse(executor.nodes or executor.prompts or policy.targets)
        state=narrow_diagnostics([policy]);audit_narrow_chain(state,4,1,request.max_new_tokens-1)
        bad=deepcopy(state);bad['commit_trace'][0]['verified'][1]['input_token']+=1
        with self.assertRaisesRegex(ValueError,'ancestry'):audit_narrow_chain(bad,4,1,request.max_new_tokens-1)

    def test_target_rejection_discards_already_complete_wrong_prefix_descendants(self):
        class WrongDraft(OracleExecutor):
            def advance(self,batch):
                super().advance(batch)
                result={}
                for lane in batch:
                    if lane.readout:
                        prefix=self.nodes[lane.key][0]
                        # Draft agrees with retrieved cycle, target disagrees.
                        token=(prefix[-1]+(2 if lane.readout=='target' else 1))%7
                        result[lane.key]=Readout(token,advantage=.3)
                return result
            def prefill(self,batch):
                super().prefill(batch)
                return {p.request.request_id:Readout((p.request.prompt[-1]+2)%7) for p in batch}
        request=Request('reject',tuple(range(7))*3,22)
        policy=NarrowSuffixChain(request,4,1);executor=WrongDraft()
        actual=Runtime(executor,1,5).run([request],lambda r:policy)
        prefix=request.prompt;output=[]
        for _ in range(request.max_new_tokens):
            token=(prefix[-1]+2)%7;prefix+=token,;output.append(token)
        self.assertEqual(actual.requests['reject'].tokens,tuple(output))
        self.assertGreater(policy.discarded_complete_targets,0)
        self.assertFalse(executor.nodes or executor.prompts or policy.targets)
        audit_narrow_chain(narrow_diagnostics([policy]),4,1,request.max_new_tokens-1)

    def test_continuous_arrivals_eos_and_budget_terminal(self):
        requests=[Request('a',tuple(range(7))*2,17),Request('eos',tuple(range(7)),23,frozenset({2})),
                  Request('later',(4,5,6,0,1),3,arrival_tick=5),Request('empty',(1,),0)]
        policies={}
        def make(r):
            p=NarrowSuffixChain(r,4,1);policies[r.request_id]=p;return p
        executor=OracleExecutor(cycle)
        report=Runtime(executor,2,10).run(requests,make,continuous=True)
        for r in requests:
            copy=Request(r.request_id,r.prompt,r.max_new_tokens,r.eos_ids)
            ar=Runtime(OracleExecutor(cycle),1,1).run([copy],lambda r:GreedyPipeline(r,4))
            self.assertEqual(report.requests[r.request_id].tokens,ar.requests[r.request_id].tokens)
        self.assertFalse(executor.nodes or executor.prompts)
        self.assertTrue(all(not p.frontier and not p.targets for p in policies.values()))

    @skipUnless(torch is not None,'Requires actual tensor/KV executor')
    def test_real_hidden_kv_matches_dense_target_with_seeded_equal_age_nodes(self):
        from bench.recurrent.ouro import OuroExecutor
        from test_recurrent_ouro import tiny_ouro,dense_recurrent
        threads=torch.get_num_threads();self.addCleanup(torch.set_num_threads,threads);torch.set_num_threads(1)
        model=tiny_ouro()
        # Every vocabulary token has a nonterminal occurrence, guaranteeing
        # retrieval regardless of the actual model's first target token.
        requests=[Request('a',tuple(range(23))*2,15),Request('b',tuple(range(22,-1,-1))*2,12)]
        policies={r.request_id:NarrowSuffixChain(r,4,1) for r in requests}
        executor=OuroExecutor(model,4,220)
        result=Runtime(executor,2,10).run(requests,lambda r:policies[r.request_id])
        for request in requests:
            prefix=request.prompt
            for _ in range(request.max_new_tokens):
                with torch.inference_mode():
                    states,_=dense_recurrent(model,prefix,4);token=model.lm_head(states[-1][-1]).argmax().item()
                prefix+=token,
            self.assertEqual(result.requests[request.request_id].tokens,prefix[len(request.prompt):])
        self.assertGreater(sum(p.seeded_nodes for p in policies.values()),0)
        self.assertFalse(executor.sequences)
        self.assertEqual(sorted(executor.free),list(range(executor.capacity)))

    def test_shared_benchmark_dispatch_reports_actual_cascades(self):
        from bench.recurrent.benchmark import run_arm
        requests=[Request('a',tuple(range(7))*2,18)]
        for arm in ('chain_suffix0','chain_suffix4'):
            executor=OracleExecutor(cycle)
            result,diagnostics=run_arm(Runtime(executor,1,5),requests,arm,1)
            state=diagnostics['narrow_chain']
            audit_narrow_chain(state,4,1,requests[0].max_new_tokens-1)
            self.assertEqual(state['lookahead'],4 if arm.endswith('4') else 0)
            if arm.endswith('4'):self.assertGreater(state['cascade_extra_commits'],0)
            self.assertTrue(all(l.topk==0 for b in executor.batches for l in b))
            self.assertFalse(executor.nodes or executor.prompts)
