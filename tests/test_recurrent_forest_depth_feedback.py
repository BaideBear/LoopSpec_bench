from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from scripts.probe_forest import probe_depths
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_runtime import OracleExecutor


def prediction(prefix, kind):
    token = (sum(prefix) + len(prefix)) % 67
    return Readout(token, ((token, .8), ((token+1)%67, .1)) if kind == "draft" else ())


class DepthOracle(BoundedOracle):
    def __init__(self, bound):
        super().__init__(bound)
        self.predict = prediction

    def advance(self, batch):
        values = super().advance(batch)
        for lane in batch:
            if lane.readout == "draft":
                prefix, completed = self.nodes[lane.key]
                correct = prediction(prefix, "target").token
                # Some prefixes recover at a deeper readout; others regress.
                wrong = ((len(prefix) % 3 == 0) != (completed in (3, 16)))
                first = (correct+int(wrong)) % 67
                values[lane.key] = Readout(first, ((first, .8), ((first+1)%67, .1)))
        return values


class DepthFeedbackTests(TestCase):
    def test_deeper_winner_replaces_top2_backup_but_never_commits_without_target(self):
        control = ForestController(4,(1,2),config=ForestConfig(5,prune_nodes=4,branching="single",
            min_confidence=1e-12,winner_only_feedback=True),loopfill=dict(suffix_budget=0))
        policy = control.make_policy(Request("a",(1,2),12));policy.start(3)
        root=policy.nodes[policy.root];root.completed=1
        policy._shallow(root,Readout(4,((4,.6),(5,.3))))
        old=policy.nodes[root.children[4]];old.completed=1
        root.completed=2
        policy._shallow(root,Readout(5,((5,.6),(4,.3))))
        removed=control.prepare((policy,))
        self.assertIn(old.key,removed.discarded)
        self.assertEqual(set(root.children),{5})
        self.assertEqual(policy.output,[3])
        self.assertEqual(policy.discarded_cells,1)

    def test_winner_feedback_is_exact_under_nonmonotonic_drafts_and_global_budget(self):
        requests=[Request('a',(1,3,1),18),Request('b',(4,5),13,eos_ids=frozenset((7,))),
                  Request('c',(3,9),20)]
        for depth,depths in ((4,(1,2,3)),(32,(8,16))):
            for nodes,allocation,continuous in product((2,4),('global','independent'),(False,True)):
                cfg=ForestConfig(nodes+1,prune_nodes=nodes,readout_depths=depths,branching='single',
                    min_confidence=1e-12,allocation=allocation,winner_only_feedback=True)
                control=ForestController(depth,(1,2),config=cfg,loopfill=dict(suffix_budget=0))
                executor=DepthOracle(3*(nodes+1))
                rs=[replace(r,arrival_tick=i*3 if continuous else 0) for i,r in enumerate(requests)]
                actual=Runtime(executor,3,3*(nodes+1)).run(rs,control.make_policy,batch_policy=control,
                                                           continuous=continuous)
                expected=Runtime(OracleExecutor(prediction),3,3).run(requests,lambda r:GreedyPipeline(r,depth))
                self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                                 {k:r.tokens for k,r in expected.requests.items()})
                for work in control.diagnostics()['work'].values():
                    self.assertEqual(work['executed'],work['committed']+work['discarded'])
                    self.assertEqual(work['outstanding'],0)

    def test_winner_feedback_rejects_configs_that_would_keep_zero_weight_paths(self):
        for change in (dict(min_confidence=0),dict(branching='all'),dict(winner_only_feedback=1)):
            cfg=dict(cells_per_request=5,prune_nodes=4,branching='single',min_confidence=1e-12,
                     winner_only_feedback=True)
            with self.assertRaises(ValueError):ForestConfig(**(cfg|change))

    def test_flat_planning_preserves_every_lane_with_feedback_eos_and_arrivals(self):
        requests = [Request("a", (1,3,1), 18), Request("b", (4,5), 13, eos_ids=frozenset((7,))),
                    Request("c", (3,9), 20)]
        for depth, depths in ((4,(1,2,3)), (32,(8,16))):
            for allocation, threshold, continuous in product(("global","independent"), (0,1e-12,.05), (False,True)):
                cfg = ForestConfig(5, prune_nodes=4, readout_depths=depths, branching="single",
                                   min_confidence=threshold, allocation=allocation, fast_prepare=True)
                rs = [replace(r, arrival_tick=i*3 if continuous else 0) for i,r in enumerate(requests)]
                runs = []
                for fast in (False, True):
                    control = ForestController(depth, (1,2), config=replace(cfg, fast_plan=fast),
                                               loopfill=dict(suffix_budget=0))
                    executor = DepthOracle(15)
                    result = Runtime(executor,3,15).run(rs,control.make_policy,batch_policy=control,
                                                       continuous=continuous)
                    report = control.diagnostics()
                    runs.append((executor.batches, {k:r.tokens for k,r in result.requests.items()},
                                 report["work"], report["pruning"]["trace"]))
                self.assertEqual(runs[0], runs[1], (depth,allocation,threshold,continuous))

    def test_later_readout_removes_unsupported_descendants_even_below_capacity(self):
        c = ForestController(4, (1,2), config=ForestConfig(5, prune_nodes=4, branching="single",
                readout_depths=(1,2,3), min_confidence=1e-12), loopfill=dict(suffix_budget=0))
        p = c.make_policy(Request("a", (1,2), 12));p.start(3)
        root = p.nodes[p.root];root.completed = 1
        p._shallow(root, Readout(4, ((4,.8),(5,.1))))
        child = p.nodes[root.children[4]];child.completed = 1
        grandchild = p._new(7, child, .9)
        root.completed = 3
        p._shallow(root, Readout(8, ((8,.8),(9,.1))))
        retention = c.prepare((p,))
        self.assertEqual(set(retention.discarded), {child.key, grandchild.key})
        self.assertEqual(set(root.children), {8})
        self.assertEqual(p.discarded_cells, 1)
        self.assertFalse(c.pruning_trace[0]["kept"] > c.pruning_trace[0]["budget"])

    def test_exactness_with_nonmonotonic_feedback_eos_arrivals_and_all_depths(self):
        requests = [Request("a", (1,3,1), 18), Request("b", (4,5), 13, eos_ids=frozenset((7,))),
                    Request("c", (3,9), 20)]
        for depth, depths in ((4,(1,2,3)), (32,(8,16))):
            for allocation, threshold, continuous in product(("global","independent"), (0,1e-12,.05), (False,True)):
                with self.subTest(depth=depth, allocation=allocation, threshold=threshold, continuous=continuous):
                    c = ForestController(depth, (1,2), config=ForestConfig(5, prune_nodes=4,
                        readout_depths=depths, branching="single", min_confidence=threshold,
                        allocation=allocation, fast_prepare=True), loopfill=dict(suffix_budget=0))
                    e = DepthOracle(15)
                    rs = [replace(r,arrival_tick=i*3 if continuous else 0) for i,r in enumerate(requests)]
                    actual = Runtime(e,3,15).run(rs,c.make_policy,batch_policy=c,continuous=continuous)
                    expected = Runtime(OracleExecutor(prediction),3,3).run(requests,lambda r:GreedyPipeline(r,depth))
                    self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                                     {k:r.tokens for k,r in expected.requests.items()})
                    self.assertEqual({lane.loop+1 for batch in e.batches for lane in batch
                                      if lane.readout == "draft"}, set(depths))
                    self.assertFalse(e.nodes or e.prompts)
                    for w in c.diagnostics()["work"].values():
                        self.assertEqual(w["executed"],w["committed"]+w["discarded"])
                        self.assertEqual(w["outstanding"],0)

    def test_checkpoint_validation_and_probe_coda_allocation(self):
        cfg = ForestConfig(5,prune_nodes=4,readout_depths=[8,16])
        self.assertEqual(cfg.readout_depths,(8,16))
        self.assertEqual(probe_depths("huginn-3.5b",["ar","wavefront","feedback4r81605"]),(32,(4,8,16)))
        self.assertEqual(probe_depths("ouro-1.4b",["ar","feedback4r123zero"]),(4,(1,2,3)))
        with self.assertRaises(ValueError):probe_depths("ouro-1.4b",["feedback4r816raw"])
        for depths in ((), (2,1), (1,1), (0,), (True,), (1.5,), "12"):
            with self.subTest(depths=depths), self.assertRaises(ValueError):
                ForestConfig(5,prune_nodes=4,readout_depths=depths)
        for depths in ((4,), (8,)):
            with self.assertRaises(ValueError):
                ForestController(4,(1,2),config=ForestConfig(5,prune_nodes=4,readout_depths=depths))
