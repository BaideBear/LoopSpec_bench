"""Causal target feedback for cross-request candidate ranking, not early exit.

Blended scores are unvalidated ranking heuristics, not acceptance certificates.
Labels come only from committed roots, never speculative targets.
"""
from collections import deque
from hashlib import sha256
from math import isfinite

from bench.common import digest
from .forest import ForestController, ForestTree


class TargetFeedback:
    def __init__(self, prior=8, maximum_labels=65536):
        if type(prior) is not int or prior<1 or type(maximum_labels) is not int or maximum_labels<1:
            raise ValueError('Target feedback needs a positive prior and bounded deduplication')
        self.prior,self.maximum_labels=prior,maximum_labels
        self.bins={};self.seen={};self.order=deque()
        self.events=dict(labels=0,hits=0,label_updates=0,duplicate_labels=0,conflicting_duplicates=0,evicted_label_keys=0)

    @staticmethod
    def feature(checkpoint,rank,probability):
        if (type(checkpoint) is not int or checkpoint<1 or type(rank) is not int or rank not in (1,2)
                or type(probability) not in (int,float) or not isfinite(probability) or not 0<=probability<=1):
            raise ValueError('Feedback features need an actual depth, Top2 rank and finite probability')
        return checkpoint,rank,min(9,int(probability*10))

    def observe(self,prefix,feature,predicted,target):
        key=prefix,feature,predicted
        hit=predicted==target
        if key in self.seen:
            self.events['duplicate_labels']+=1
            old=self.seen[key]
            if old is not None and old!=hit:
                # Contradictory same-prefix labels (for example kernel drift)
                # cannot be made causal evidence by choosing the first lane.
                self.seen[key]=None
                counts=self.bins[feature];counts[0]-=int(old);counts[1]-=1
                self.events['labels']-=1;self.events['hits']-=int(old)
                self.events['conflicting_duplicates']+=1
                return 'quarantined_conflict'
            return 'duplicate' if old is not None else 'already_quarantined'
        if len(self.order)==self.maximum_labels:
            self.seen.pop(self.order.popleft());self.events['evicted_label_keys']+=1
        self.order.append(key);self.seen[key]=hit
        counts=self.bins.setdefault(feature,[0,0]);counts[0]+=int(hit);counts[1]+=1
        self.events['labels']+=1;self.events['hits']+=int(hit);self.events['label_updates']+=1
        return 'added'

    def score(self,feature,probability):
        # Structural zeros stay zero; feedback creates no new proposal.
        if probability==0:return 0.
        hits,total=self.bins.get(feature,(0,0))
        if not total:return probability
        return (self.prior*probability+hits)/(self.prior+total)

    def diagnostics(self):
        return dict(prior=self.prior,maximum_labels=self.maximum_labels,retained_label_keys=len(self.seen),
            **self.events,bins=[dict(depth=d,rank=r,probability_bin=b,hits=v[0],labels=v[1])
                               for (d,r,b),v in sorted(self.bins.items())])


class FeedbackTree(ForestTree):
    def __init__(self,*args,feedback,witness=None,**kwargs):
        self.feedback=feedback
        self.feedback_witness=witness
        self.pending_feedback={};self.edge_features={}
        self.feedback_work=dict(readouts=0,rescored_edges=0,changed_edges=0,censored_predictions=0)
        super().__init__(*args,**kwargs)
        self.prefix_signature=bytes.fromhex(digest(self.request.prompt))
        original=self._commit_hook
        def on_commit(root,token):
            # The root prefix is verified; output has not yet appended token.
            # Wrong-prefix target readouts never produce training labels.
            if root.key!=self.root or root.completed!=self.depth or root.target!=token:
                raise RuntimeError('Feedback labels require a fully computed current target root')
            for feature,predicted,probability in self.pending_feedback.pop(root.key,()):
                action=self.feedback.observe(self.prefix_signature,feature,predicted,token)
                if self.feedback_witness is not None:
                    self.feedback_witness(dict(request_id=self.request.request_id,output_index=len(self.output),
                        prefix_sha256=self.prefix_signature.hex(),root_completed=root.completed,
                        checkpoint=feature[0],rank=feature[1],probability_bin=feature[2],
                        draft_probability=probability,predicted=predicted,target=token,action=action))
            if original is not None:original(root,token)
        self._commit_hook=on_commit

    def _append(self,token):
        super()._append(token)
        self.prefix_signature=sha256(self.prefix_signature+str(token).encode('ascii')+b'\0').digest()

    def _shallow(self,node,readout):
        previous_children=set(node.children.values())
        super()._shallow(node,readout)
        self.feedback_work['readouts']+=1
        observations=[];features={}
        for rank,(token,probability) in enumerate(readout.top,1):
            feature=self.feedback.feature(node.completed,rank,probability)
            observations.append((feature,token,probability));features[token]=(feature,probability)
        self.pending_feedback.setdefault(node.key,[]).extend(observations)
        for token,key in node.children.items():
            # Do not replace a newly retrieved suffix frequency by a draft
            # probability merely because its token happens to appear in Top2.
            if token in features and (key in previous_children or self.nodes[key].shallow_seen):
                self.edge_features[key]=features[token]
            else:self.edge_features.pop(key,None)

    def rescore(self,enabled):
        if not enabled:return
        for key,(feature,probability) in self.edge_features.items():
            if key==self.root:continue
            node=self.nodes[key];score=self.feedback.score(feature,probability)
            self.feedback_work['rescored_edges']+=1
            self.feedback_work['changed_edges']+=score!=node.weight
            node.weight=score

    def _retain(self,keep):
        super()._retain(keep)
        for key in self.pending_feedback.keys()-self.nodes.keys():
            self.feedback_work['censored_predictions']+=len(self.pending_feedback.pop(key))
        for key in self.edge_features.keys()-self.nodes.keys():self.edge_features.pop(key)


class TargetFeedbackController(ForestController):
    def __init__(self,*args,feedback_scope='shared',prior=8,**kwargs):
        if feedback_scope not in ('raw','shared','request'):
            raise ValueError('Use bookkeeping-only, shared, or per-request feedback')
        self.feedback_scope=feedback_scope
        self.shared_feedback=TargetFeedback(prior)
        self.request_feedback={}
        self.label_witnesses=[];self.omitted_witnesses=0
        self.tree_type=self._feedback_tree
        super().__init__(*args,**kwargs)
        cfg=self.config
        if (cfg.prune_nodes is None or cfg.branching!='single' or cfg.winner_only_feedback
                or cfg.argmax_winner or cfg.incumbent_compare or cfg.feedback_decay is not None
                or cfg.skip_feedback_confidence is not None or cfg.wait_top1 or cfg.checkpoints!='all'
                or any(b[2]!='single' for b in cfg.active_bands) or cfg.residency_priority!='probability'):
            raise ValueError('Target feedback requires bounded raw Top2 single-branch checkpoints')

    def _feedback_tree(self,request,*args,**kwargs):
        if request.sampling is not None:
            raise ValueError('Target feedback is a greedy-only development control')
        feedback=(self.request_feedback.setdefault(request.request_id,TargetFeedback(self.shared_feedback.prior))
                  if self.feedback_scope=='request' else self.shared_feedback)
        return FeedbackTree(request,*args,feedback=feedback,witness=self._record_witness,**kwargs)

    def _record_witness(self,row):
        if len(self.label_witnesses)<32:self.label_witnesses.append(row)
        else:self.omitted_witnesses+=1

    def prepare(self,policies):
        # Only the common next-window boundary applies updated scores.
        for policy in policies:policy.rescore(self.feedback_scope!='raw')
        return super().prepare(policies)

    def diagnostics(self):
        state=super().diagnostics()
        state['target_feedback']=dict(scope=self.feedback_scope,
            score_kind='unvalidated_target_feedback_ranking',labels='committed_verified_roots_only',
            learning_state='reset_for_every_run_arm',shared=self.shared_feedback.diagnostics(),
            label_witnesses=self.label_witnesses,omitted_witnesses=self.omitted_witnesses,
            requests={k:v.diagnostics() for k,v in self.request_feedback.items()},
            work={k:dict(p.feedback_work) for k,p in self.trees.items()})
        return state
