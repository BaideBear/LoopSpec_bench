from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_runtime import OracleExecutor


def prediction(prefix, kind):
    target = prefix[-1] % 4 + 1
    wrong = (target+1) % 4 + 1
    top = ((target,.9),(wrong,.08)) if len(prefix)%3 else ((wrong,.8),(target,.1))
    return Readout(target if kind == "target" else top[0][0], top if kind == "draft" else ())


class SuffixGateTests(TestCase):
    def make(self, threshold=.7, **kwargs):
        c=ForestController(4,(1,2),config=ForestConfig(9,prune_nodes=8,branching="single",
                           suffix_trigger="draft",suffix_confidence=threshold,**kwargs),
                           loopfill=dict(indexed=True))
        p=c.make_policy(Request("a",(1,2,3,4,1,2,3,4,1,2),20))
        p.start(3)
        return c,p,p.nodes[p.root]

    def test_skips_unconditional_root_query_but_confident_child_queries_same_history(self):
        c,p,root=self.make()
        self.assertEqual(len(p.nodes),1)
        self.assertEqual(p.suffix_counts["skipped_root_queries"],1)
        root.completed=1
        p._shallow(root,Readout(4,((4,.9),(9,.05))))
        self.assertEqual(p.suffix_counts["queries"],1)
        self.assertGreater(p.suffix_counts["created"],0)
        self.assertTrue(any(p._suffix_origin(n) for n in p.nodes.values()))
        self.assertFalse(p._suffix_origin(p.nodes[root.children[4]]))

    def test_weak_prediction_can_requery_after_later_checkpoint_increases_confidence(self):
        c,p,root=self.make()
        root.completed=1
        p._shallow(root,Readout(4,((4,.4),(9,.3))))
        child=root.children[4]
        self.assertTrue(p.nodes[child].shallow_seen)
        self.assertEqual(p.suffix_counts["queries"],0)
        self.assertEqual(p.suffix_counts["below_threshold"],1)
        root.completed=2
        p._shallow(root,Readout(4,((4,.7),(9,.2))))
        self.assertEqual(p.suffix_counts["queries"],1)
        p._shallow(root,Readout(4,((4,.9),(9,.05))))
        self.assertEqual(p.suffix_counts["queries"],1)
        self.assertEqual(p.suffix_counts["eligible"],2)
        p.keep({p.root})
        self.assertFalse(p._queried_candidates)

    def test_matches_on_eos_or_output_limit_do_not_claim_reused_progress(self):
        for eos in (False,True):
            _,p,root=self.make()
            child=p._new(4,root,.7,origin=("suffix",None,None));child.completed=2
            if eos:p.request=replace(p.request,eos_ids=frozenset((4,)))
            else:p.request=replace(p.request,max_new_tokens=2)
            p._commit_hook(root,4)
            self.assertEqual(p.suffix_counts["matched_progress"],0)

    def test_exactness_lifetimes_and_source_work_accounting(self):
        requests=[Request("a",(1,2,3,4,1,2),18),Request("b",(3,4,1),16,eos_ids=frozenset((4,))),
                  Request("c",(2,3,4,1),17)]
        total_created=total_matched=0
        for depth,threshold,allocation,continuous in product((4,32),(0.0,.7,.99),("global","independent"),(False,True)):
            with self.subTest(depth=depth,threshold=threshold,allocation=allocation,continuous=continuous):
                c=ForestController(depth,(1,2) if depth==4 else (4,8),config=ForestConfig(5,prune_nodes=4,
                    branching="single",allocation=allocation,suffix_trigger="draft",suffix_confidence=threshold),
                    loopfill=dict(indexed=True))
                executor=BoundedOracle(15);executor.predict=prediction
                rs=[replace(r,arrival_tick=i*3 if continuous else 0) for i,r in enumerate(requests)]
                actual=Runtime(executor,3,15).run(rs,c.make_policy,batch_policy=c,continuous=continuous)
                expected=Runtime(OracleExecutor(prediction),3,3).run(requests,lambda r:GreedyPipeline(r,depth))
                self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                                 {k:r.tokens for k,r in expected.requests.items()})
                report=c.diagnostics()
                for key,s in report["suffix"].items():
                    self.assertEqual(s["outstanding"],0)
                    self.assertEqual(s["executed"],s["committed"]+s["discarded"])
                    self.assertEqual(s["eligible"],s["below_threshold"]+s["triggered"])
                    self.assertEqual(s["queries"],s["triggered"])
                    self.assertLessEqual(s["executed"],report["work"][key]["executed"])
                    self.assertLessEqual(s["matched_progress"],s["matched_children"]*depth)
                    total_created+=s["created"];total_matched+=s["matched_children"]
                self.assertFalse(executor.nodes or executor.prompts)
                self.assertTrue(all(not p._queried_candidates for p in c.trees.values()))
        self.assertGreater(total_created,0);self.assertGreater(total_matched,0)

    def test_invalid_suffix_controls_rejected(self):
        for kw in (dict(suffix_trigger="invalid"),dict(suffix_trigger="draft"),dict(suffix_confidence=.7),
                   dict(suffix_confidence=float("nan")),dict(suffix_trigger="draft",suffix_confidence=2)):
            with self.subTest(kw=kw),self.assertRaises(ValueError):ForestConfig(**kw)

    def test_under_budget_fast_path_preserves_every_executed_lane_and_allocation(self):
        requests=[Request("a",(1,2,3,4,1,2),23),Request("b",(3,4,1),19),Request("c",(2,3,4),16)]
        total_fast=0
        for allocation,n,threshold in product(("global","independent"),(1,4,16),(0.0,.1)):
            runs=[]
            for fast in (False,True):
                c=ForestController(4,(1,2),config=ForestConfig(n+1,prune_nodes=n,allocation=allocation,
                    branching="single",suffix_trigger="draft",suffix_confidence=.7,
                    min_confidence=threshold,fast_prepare=fast),loopfill=dict(indexed=True))
                executor=OracleExecutor(prediction)
                result=Runtime(executor,3,3*(n+1)).run(requests,c.make_policy,batch_policy=c)
                runs.append((executor.batches,{k:v.tokens for k,v in result.requests.items()},c.diagnostics()))
            a,b=runs
            self.assertEqual(a[:2],b[:2])
            for key in ("work","suffix","generation"):
                self.assertEqual(a[2][key],b[2][key])
            for key in ("proposed_node_steps","kept_node_steps","discarded_nodes", "discarded_computed_nodes",
                        "max_request_candidates","trace"):
                self.assertEqual(a[2]["pruning"][key],b[2]["pruning"][key])
            total_fast+=b[2]["pruning"]["unpruned_prepares"]
            if threshold:self.assertEqual(b[2]["pruning"]["unpruned_prepares"],0)
        self.assertGreater(total_fast,0)
