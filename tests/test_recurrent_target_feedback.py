"""Causal labels, actual cross-request allocation and exact target outputs."""
from dataclasses import replace
from hashlib import sha256
from itertools import product
from unittest import TestCase

import torch

from bench.recurrent.forest import ForestConfig,ForestController
from bench.recurrent.ouro import OuroExecutor
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout,Request,Runtime
from bench.recurrent.target_feedback import TargetFeedback,TargetFeedbackController
from bench.common import digest
from scripts.plan_forest_mixed64 import arm_specs
from scripts.probe_forest import ARMS,probe_depths
from test_recurrent_forest_depth_feedback import DepthOracle,prediction
from test_recurrent_ouro import tiny_ouro,dense_recurrent
from test_recurrent_runtime import OracleExecutor


def config(depth,allocation='global'):
    return ForestConfig(4,prune_nodes=3,allocation=allocation,branching='single',
        readout_depths=(1,2,3) if depth==4 else (8,16,24),fast_prepare=True,fast_plan=True,event_accounting=True)


class TargetFeedbackTests(TestCase):
    def test_cold_ranking_zero_support_and_duplicate_verified_prefixes(self):
        table=TargetFeedback(prior=8,maximum_labels=2)
        a=table.feature(1,1,.8);b=table.feature(3,1,.8)
        self.assertEqual(table.score(a,.8),.8)
        table.observe(b'prefix',a,7,9)
        self.assertLess(table.score(a,.8),.8)
        for _ in range(63):table.observe(b'prefix',a,7,9)
        table.observe(b'prefix',a,7,7)
        self.assertEqual((table.events['labels'],table.events['duplicate_labels'],table.events['conflicting_duplicates']),(0,64,1))
        self.assertEqual(table.score(a,.8),.8);self.assertEqual(table.score(a,0.),0.)
        self.assertEqual(table.score(b,.8),.8)
        table.observe(b'other',b,7,7);table.observe(b'third',b,7,7)
        self.assertEqual(len(table.seen),2);self.assertEqual(table.events['evicted_label_keys'],1)

    def test_conflicting_same_prefix_labels_do_not_choose_the_first_request(self):
        states=[]
        for labels in ((7,9,7),(9,7,9)):
            table=TargetFeedback();feature=table.feature(3,1,.8)
            for target in labels:table.observe(b'prefix',feature,7,target)
            states.append((table.score(feature,.8),table.bins,table.events))
        self.assertEqual(*states)

    def test_bookkeeping_only_preserves_every_original_lane_and_work_count(self):
        requests=[Request('a',(1,3,1),12),Request('b',(4,5),9,frozenset({7})),Request('c',(3,9),14)]
        for depth,continuous in product((4,32),(False,True)):
            rs=[replace(r,arrival_tick=i*3 if continuous else 0) for i,r in enumerate(requests)]
            runs=[]
            for feedback in (False,True):
                cls=TargetFeedbackController if feedback else ForestController
                extra=dict(feedback_scope='raw') if feedback else {}
                c=cls(depth,(1,2) if depth==4 else (4,8),config=config(depth),loopfill=dict(suffix_budget=0),**extra)
                e=DepthOracle(12);r=Runtime(e,3,12,quiet_window=1 if continuous else 8).run(rs,c.make_policy,batch_policy=c,continuous=continuous)
                runs.append((e.batches,e.commits,e.discarded,{k:v.tokens for k,v in r.requests.items()},c.diagnostics()['work']))
                if feedback:self.assertGreater(c.diagnostics()['target_feedback']['shared']['labels'],0)
            self.assertEqual(*runs)

    def test_unverified_or_wrong_prefix_targets_never_train_and_evictions_are_censored(self):
        c=TargetFeedbackController(4,(1,2),config=config(4),loopfill=dict(suffix_budget=0))
        p=c.make_policy(Request('a',(1,2),12));p.start(3)
        root=p.nodes[p.root];root.completed=1
        p._shallow(root,Readout(4,((4,.8),(5,.1))))
        child=p.nodes[root.children[4]];child.completed=1
        p._shallow(child,Readout(6,((6,.8),(7,.1))))
        with self.assertRaisesRegex(RuntimeError,'fully computed'):p._commit_hook(root,4)
        child.completed=4;child.target=6
        with self.assertRaisesRegex(RuntimeError,'current target root'):p._commit_hook(child,6)
        self.assertEqual(c.shared_feedback.events['labels'],0)
        p.keep({p.root})
        self.assertEqual(c.shared_feedback.events['labels'],0)
        self.assertEqual(p.feedback_work['censored_predictions'],2)
        root.completed=4;root.target=4;p._commit_hook(root,4)
        self.assertEqual(c.shared_feedback.events['labels'],2)

    def test_target_feedback_reallocates_a_real_shared_budget_but_keeps_all_roots(self):
        cfg=replace(config(4),cells_per_request=3,prune_nodes=2)
        c=TargetFeedbackController(4,(1,2),config=cfg,loopfill=dict(suffix_budget=0))
        a,b=[c.make_policy(Request(key,(2,),20)) for key in ('a','b')]
        for p,checkpoint in ((a,1),(b,3)):
            p.start(1);parent=p.nodes[p.root]
            feature=c.shared_feedback.feature(checkpoint,1,.8)
            for token in (3,4,5):
                child=p._new(token,parent,.8);p.edge_features[child.key]=(feature,.8);parent=child
            for i in range(64):c.shared_feedback.observe(str(i).encode(),feature,3,7 if p is a else 3)
        before=({k:n.weight for k,n in a.nodes.items()},{k:n.weight for k,n in b.nodes.items()})
        retention=c.prepare((a,b))
        self.assertEqual((len(a.nodes)-1,len(b.nodes)-1),(1,3))
        self.assertEqual(len(retention.discarded),2)
        self.assertTrue(a.root in a.nodes and b.root in b.nodes)
        self.assertTrue(all(n.key==p.root or n.parent in p.nodes for p in (a,b) for n in p.nodes.values()))
        self.assertEqual(c.diagnostics()['pruning']['trace'][0]['budget'],4)
        self.assertTrue(before)

    def test_exact_outputs_and_cell_conservation_with_nonmonotonic_feedback_eos_and_arrivals(self):
        requests=[Request('a',(1,3,1),18),Request('b',(4,5),13,frozenset({7})),Request('c',(3,9),20)]
        for depth,scope,allocation,continuous in product((4,32),('shared','request'),('global','independent'),(False,True)):
            rs=[replace(r,arrival_tick=i*3 if continuous else 0) for i,r in enumerate(requests)]
            c=TargetFeedbackController(depth,(1,2) if depth==4 else (4,8),config=config(depth,allocation),
                                       loopfill=dict(suffix_budget=0),feedback_scope=scope)
            e=DepthOracle(12);r=Runtime(e,3,12,quiet_window=1 if continuous else 8).run(rs,c.make_policy,batch_policy=c,continuous=continuous)
            gold=Runtime(OracleExecutor(prediction),3,3).run(requests,lambda r:GreedyPipeline(r,depth))
            self.assertEqual({k:v.tokens for k,v in r.requests.items()},{k:v.tokens for k,v in gold.requests.items()})
            self.assertFalse(e.nodes or e.prompts)
            for witness in c.diagnostics()['target_feedback']['label_witnesses']:
                request=next(q for q in requests if q.request_id==witness['request_id'])
                target=gold.requests[request.request_id].tokens
                signature=bytes.fromhex(digest(request.prompt))
                for token in target[:witness['output_index']]:
                    signature=sha256(signature+str(token).encode('ascii')+b'\0').digest()
                self.assertEqual(witness['prefix_sha256'],signature.hex())
                self.assertEqual(witness['target'],target[witness['output_index']])
                self.assertEqual(witness['root_completed'],depth)
            for work in c.diagnostics()['work'].values():
                self.assertEqual(work['executed'],work['committed']+work['discarded']);self.assertEqual(work['outstanding'],0)

    def test_real_tensor_kv_matches_dense_full_target_and_releases_every_slot(self):
        previous=torch.get_num_threads();torch.set_num_threads(1);self.addCleanup(torch.set_num_threads,previous)
        requests=[Request('a',(1,4,1,4),12),Request('b',(8,2),9)]
        model=tiny_ouro();expected={}
        with torch.inference_mode():
            for request in requests:
                tokens=[]
                for _ in range(request.max_new_tokens):
                    hidden,_=dense_recurrent(model,request.prompt+tuple(tokens),4)
                    tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                expected[request.request_id]=tuple(tokens)
            for scope in ('raw','shared','request'):
                c=TargetFeedbackController(4,(1,2),config=config(4),loopfill=dict(suffix_budget=0),feedback_scope=scope)
                e=OuroExecutor(model,4,capacity=160)
                r=Runtime(e,2,8).run(requests,c.make_policy,batch_policy=c)
                self.assertEqual({k:v.tokens for k,v in r.requests.items()},expected)
                self.assertFalse(e.sequences);self.assertEqual(sorted(e.free),list(range(160)))

    def test_development_aliases_keep_their_base_shapes_and_cannot_enter_formal_plans(self):
        for model,base,suffix in (('ouro-1.4b','load_joint16_ouro','_ouro'),
                                  ('huginn-3.5b','load_single16_middle12_copy8_quiet_metadata','')):
            _,options,cfg=ARMS[base]
            aliases=['target_feedback_'+s+suffix for s in ('raw','shared','request')]
            for label in aliases:
                self.assertEqual(ARMS[label][1],options);self.assertEqual(ARMS[label][2],cfg)
                self.assertEqual(probe_depths(model,[label]),probe_depths(model,[base]))
                with self.assertRaises(ValueError):arm_specs(model,1 if suffix else 8,label)
