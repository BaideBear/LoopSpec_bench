"""Rank new suffix work globally, without stalling an existing causal chain."""
from heapq import heappop, heappush
from math import prod

from .narrow_budget import FeedbackNarrowChain
from .runtime import Retention
from .suffix import best_suffix_tree


class AdmissionChain(FeedbackNarrowChain):
    def _seed(self):
        # Runtime's batch prepare admits speculative nodes. Per-request step
        # still owns every draft correction and every full-target commit.
        pass

    def propose(self):
        limit=min(self.width,self.request.max_new_tokens-len(self.output)+1)
        budget=min(self.lookahead,limit-len(self.frontier))
        if budget<=0:return ()
        query=self.request.prompt+tuple(self.output)+tuple(n.token for n in self.frontier[1:])
        self.queries+=1
        tree=best_suffix_tree(query,self.index,(),budget,max_suffix=64)
        prefix=();score=prod(self.weights.get(n.key,1.) for n in self.frontier[1:]);result=[]
        for _ in range(budget):
            choices=[edge for edge in tree if edge.path[:-1]==prefix]
            if not choices:break
            edge=min(choices,key=lambda e:(-e.score,e.path))
            score*=edge.probability
            result.append((edge.path[-1],edge.probability,score));prefix=edge.path
        return tuple(result)

    def admit(self,proposal):
        token,probability,_=proposal
        node=self._birth(token,self.frontier[-1]);self._seed_weight(node.key,probability)
        self.frontier.append(node);self.seeded_nodes+=1
        return node.key


class NarrowAdmissionController:
    """Protect all existing work; share only admission space up to three rows.

    The nominal envelope is 3A; existing chains can exceed it after ordinary
    draft updates. That carry is explicit, cannot admit additional candidates,
    and is never counted as borrowing. This is not a hard cap on execution.
    """
    def __init__(self,depth,draft_depth,*,allocation='global'):
        if depth!=4 or allocation not in ('global','independent'):
            raise ValueError('Narrow admission currently qualifies only Ouro')
        self.depth,self.draft_depth,self.allocation=depth,draft_depth,allocation
        self.policies=[];self.steps=self.root_cells=self.existing_cells=self.selected_cells=0
        self.proposed_nodes=self.admitted_nodes=self.declined_nodes=0
        self.expansion_cells=self.expansion_passes=self.borrowing_passes=self.max_rows=0
        self.trace=[]

    def make_policy(self,request):
        p=AdmissionChain(request,self.depth,self.draft_depth);self.policies.append(p);return p

    def prepare(self,policies):
        before=[len(p.frontier) for p in policies];base=3*len(policies);existing=sum(before)
        budget=max(base,existing);space=budget-existing
        proposals=[p.propose() if space else () for p in policies]
        counts=[0]*len(policies);heap=[]
        for i,candidates in enumerate(proposals):
            if candidates:heappush(heap,(-candidates[0][2],i,0))
        if self.allocation=='global':
            while space and heap:
                _,i,j=heappop(heap);counts[i]+=1;space-=1
                if j+1<len(proposals[i]):heappush(heap,(-proposals[i][j+1][2],i,j+1))
        else:
            # Same admission envelope; independent requests cannot exceed
            # their own three-row share. Rotate ties, preserve each prefix.
            for _ in range(2):
                for offset in range(len(policies)):
                    i=(offset+self.steps)%len(policies)
                    if space and counts[i]<len(proposals[i]) and before[i]+counts[i]<3:
                        counts[i]+=1;space-=1
        admitted=[]
        for p,candidates,count in zip(policies,proposals,counts,strict=True):
            keys=[p.admit(proposal) for proposal in candidates[:count]]
            admitted.append(keys)
            if keys:
                p.hits+=1
                if len(p.seed_trace)<12:
                    p.seed_trace.append(dict(output_length=len(p.output),nodes=keys,
                        tokens=[proposal[0] for proposal in candidates[:count]],width=len(p.frontier),
                        local_history_length=len(p.request.prompt)+len(p.output)))
        selected=sum(len(p.frontier) for p in policies)
        offered=sum(map(len,proposals));added=sum(counts)
        borrowing=any(n+c>max(3,n) for n,c in zip(before,counts,strict=True))
        self.proposed_nodes+=offered;self.admitted_nodes+=added;self.declined_nodes+=offered-added
        self.existing_cells+=existing;self.expansion_cells+=budget-base;self.expansion_passes+=budget>base
        self.borrowing_passes+=borrowing
        if len(self.trace)<24:
            self.trace.append(dict(step=self.steps+1,active=len(policies),base_budget=base,budget=budget,
                existing=existing,selected=selected,proposed=offered,admitted=added,
                per_request={p.request.request_id:dict(existing=n,proposals=len(candidates),admitted=c,
                    scores=[v[2] for v in candidates],keys=keys)
                    for p,n,candidates,c,keys in zip(policies,before,proposals,counts,admitted,strict=True)},
                borrowing=borrowing,all_existing_advanced=True))
        return Retention()

    def plan(self,policies):
        groups=tuple(p.plan() for p in policies)
        if any(len(plan)!=len(p.frontier) or plan[0].key!=p.frontier[0].key
               for p,plan in zip(policies,groups,strict=True)):
            raise ValueError('Admission must advance every existing node and exact root')
        width=sum(map(len,groups));self.steps+=1;self.root_cells+=len(policies)
        self.selected_cells+=width;self.max_rows=max(self.max_rows,width)
        return groups

    def observe(self,policies,groups,elapsed):pass

    def diagnostics(self):
        return dict(kind='narrow-confidence-admission-v1',allocation=self.allocation,cells_per_request=3,
            confidence='suffix_frequency_times_cross_depth_winner_rank_not_probability',
            mandatory='every_existing_node_no_execution_pause',steps=self.steps,root_cells=self.root_cells,
            existing_cells=self.existing_cells,selected_cells=self.selected_cells,
            proposed_nodes=self.proposed_nodes,admitted_nodes=self.admitted_nodes,declined_nodes=self.declined_nodes,
            expansion_cells=self.expansion_cells,expansion_passes=self.expansion_passes,
            borrowing_passes=self.borrowing_passes,max_rows=self.max_rows,trace=self.trace,
            feedback_agreements=sum(p.feedback_agreements for p in self.policies),
            feedback_disagreements=sum(p.feedback_disagreements for p in self.policies))
