"""IFM layer/cache adapter driven by LoopSpec's unmodified pipeline scheduler.

This diagnostic executor runs lane arithmetic serially to keep AR and verification
operator shapes identical. It measures acceptance, not SGLang/CUDA-graph speed.
Each logical recurrence and post-readout depth has its own causal KV timeline.
"""
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import sys

import torch
from bench.common import ROOT

PIPELINE_PATH=ROOT/'third_party/loopspec/sglang_recurrent/loopspec/pipeline.py'
spec=importlib.util.spec_from_file_location('ifm_native_loopspec_pipeline',PIPELINE_PATH)
pipeline=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=pipeline
spec.loader.exec_module(pipeline)


@dataclass
class Branch:
    parent: object
    position: int
    hidden: torch.Tensor | None = None
    injected: torch.Tensor | None = None
    cache: dict = field(default_factory=dict)


class IfmLoopModel:
    def __init__(self,model,tokenizer,config):
        self.model,self.tokenizer,self.config=model,tokenizer,config
        self.device=next(model.parameters()).device
        self.depth=config.loop_times
        self.start=model.loop_start_layer
        self.end=model.loop_end_layers
        self.arch=config.arch
        assert self.depth>=2 and config.num_experts>0 and config.num_activated_experts>0
        if self.arch=='huginn':
            assert config.huginn_hierarchical_state=='none','Hierarchical H/L state needs a separate scheduler'
            self.injection=model.input_injection
        else:
            assert self.arch=='transformer'
            assert model.dense_prelude_input_injection_module is None
            # Native transformer injection uses the original embeddings. The
            # released Ouro has no prelude and no injection.
            assert model.loop_input_injection_module is None or self.start==0
            self.injection=model.loop_input_injection_module
        self.readout_depths=tuple(sorted({1,max(1,self.depth//4),max(1,self.depth//2),self.depth}))
        self.base={}

    def initial_state(self,hidden,position=0):
        if self.arch=='huginn':return self.model.initialize_recurrent_state(hidden,cache_len=position)
        return hidden

    def recurrence_input(self,hidden):
        return self.model._recurrence_input(hidden) if self.arch=='huginn' else hidden

    def inject(self,hidden,injected):
        return self.injection(hidden,injected) if self.injection is not None else hidden

    def layer(self,hidden,physical,position,cache,key,parent=None):
        previous=None if parent is None else parent.cache.get(key)
        if previous is None:
            previous=self.base[key]
        assert previous[2]==position,(key,previous[2],position)
        freqs=self.model.rope.get_freqs_cis(position,position+hidden.shape[1],self.device)
        result,aux,updated=self.model.layers[physical](hidden,freqs,None,
            moe_router_load_balancing_type=None,fp32_attn_output=False,deterministic=True,cache=previous)
        assert aux is None
        cache[key]=updated
        return result

    @torch.inference_mode()
    def prefill(self,ids,readouts=None):
        if readouts is None:readouts=self.readout_depths
        self.base={};self.length=len(ids)
        tokens=torch.tensor([ids],device=self.device)
        hidden=self.model.embed(tokens)
        # Preserve the original full-sequence arithmetic during prefill.
        freqs=self.model.rope.get_freqs_cis(0,self.length,self.device)
        def call(hidden,physical,key):
            value,aux,kv=self.model.layers[physical](hidden,freqs,None,
                moe_router_load_balancing_type=None,fp32_attn_output=False,deterministic=True,cache=(None,None,0))
            assert aux is None
            self.base[key]=kv
            return value
        for physical in range(self.start):hidden=call(hidden,physical,('pre',physical))
        injected=self.recurrence_input(hidden)
        hidden=self.initial_state(injected)
        logits={}
        for step in range(self.depth):
            hidden=self.inject(hidden,injected)
            for physical in range(self.start,self.end):hidden=call(hidden,physical,('core',step,physical))
            if step+1 in readouts:
                post=hidden
                for physical in range(self.end,len(self.model.layers)):
                    post=call(post,physical,('post',step+1,physical))
                logits[step+1]=self.model.output(post,None,None)[0,-1]
        return logits

    def initialize(self,token,position,parent):
        branch=Branch(parent,position)
        hidden=self.model.embed(torch.tensor([[token]],device=self.device))
        for physical in range(self.start):
            hidden=self.layer(hidden,physical,position,branch.cache,('pre',physical),parent)
        branch.injected=self.recurrence_input(hidden)
        branch.hidden=self.initial_state(branch.injected,position)
        return branch

    def recur(self,branch,step):
        hidden=self.inject(branch.hidden,branch.injected)
        for physical in range(self.start,self.end):
            hidden=self.layer(hidden,physical,branch.position,branch.cache,('core',step,physical),branch.parent)
        branch.hidden=hidden

    def readout(self,branch,depth):
        hidden=branch.hidden
        for physical in range(self.end,len(self.model.layers)):
            hidden=self.layer(hidden,physical,branch.position,branch.cache,('post',depth,physical),branch.parent)
        return self.model.output(hidden,None,None)[0,0]

    @torch.inference_mode()
    def ar(self,ids,budget):
        initial=self.prefill(ids)[self.depth]
        first=int(initial.argmax())
        tokens=[first];parent=None;events=[dict(index=0,logits=initial.detach().cpu())]
        for index in range(1,budget):
            branch=self.initialize(tokens[-1],len(ids)+index-1,parent)
            for step in range(self.depth):self.recur(branch,step)
            logits=self.readout(branch,self.depth)
            tokens.append(int(logits.argmax()))
            events.append(dict(index=index,logits=logits.detach().cpu()))
            # Cache entries already contain the complete causal prefix.
            branch.parent=None
            parent=branch
        return tokens,events

    @torch.inference_mode()
    def speculate(self,ids,budget,first,second=None):
        schedule=pipeline.PipelineSchedule(self.depth,first,None if second is None else second//first)
        first_token=int(self.prefill(ids)[self.depth].argmax())
        adapter=IfmExecutor(self,schedule)
        tokens=pipeline.continue_pipelined(first_token,budget,adapter)
        return tokens,adapter


class IfmExecutor:
    def __init__(self,model,schedule):
        self.model,self.schedule=model,schedule
        self.branches={}
        self.counts=dict(final_verifications=0,x1_accepted=0,x1_rejected=0,
                         x2_accepted=0,x2_rejected=0,x2_available_after_x1_fail=0,
                         q1_readouts=0,q2_readouts=0,started_branches=0,discarded_branches=0)
        self.events=[]

    def should_stop(self,tokens):return False

    def forward(self,lanes):
        results=[]
        for lane in lanes:
            if lane.stage==0:
                parent=self.branches.get(lane.parent_branch)
                if lane.parent_branch is not None:assert parent is not None
                branch=self.model.initialize(lane.token,self.model.length+lane.index-1,parent)
                self.branches[lane.branch]=branch
                self.counts['started_branches']+=1
            branch=self.branches[lane.branch]
            for step in range(lane.stage,lane.stage+self.schedule.step_size):self.model.recur(branch,step)
            depth=lane.stage+self.schedule.step_size
            final=depth==self.schedule.stages
            endpoint=self.schedule.endpoint_kinds.get(depth-1)
            if endpoint is None:
                results.append(pipeline.PipelineResult(lane.branch,0));continue
            logits=self.model.readout(branch,depth)
            prediction=int(logits.argmax())
            accepted_stage=None
            proposed=endpoint=='q1' or (endpoint=='q2' and prediction!=lane.first_token)
            if endpoint=='q1':self.counts['q1_readouts']+=1
            if endpoint=='q2':self.counts['q2_readouts']+=1
            if final:
                assert lane.first_token is not None
                self.counts['final_verifications']+=1
                accepted=prediction==lane.first_token
                self.counts['x1_accepted' if accepted else 'x1_rejected']+=1
                if accepted:accepted_stage=self.schedule.proposal_stage
                elif lane.second_token is not None:
                    self.counts['x2_available_after_x1_fail']+=1
                    second=prediction==lane.second_token
                    self.counts['x2_accepted' if second else 'x2_rejected']+=1
                    if second:accepted_stage=self.schedule.second_stage
                top,indices=logits.float().topk(2)
                self.events.append(dict(index=lane.index,input_token=lane.token,prediction=prediction,
                    first=lane.first_token,second=lane.second_token,accepted_stage=accepted_stage,
                    top_two_margin=float(top[0]-top[1]),top_two=indices.tolist()))
                branch.parent=None
            results.append(pipeline.PipelineResult(state=lane.branch,prediction=prediction,proposed=proposed,
                accepted_stage=accepted_stage,proposal_action='argmax' if endpoint=='q2' and proposed else None))
        return results

    def retain_branches(self,lanes,accepted_stage=None):
        live={lane.branch for lane in lanes}
        # Parent objects remain reachable through live descendants. Once all
        # current lanes have their depth-specific complete prefix, old ancestors
        # are naturally released; speculative siblings never share mutable KV.
        previous=set(self.branches)
        self.branches={key:value for key,value in self.branches.items() if key in live or any(
            lane.parent_branch==key and lane.stage==0 for lane in lanes)}
        self.counts['discarded_branches']+=len(previous-set(self.branches))
