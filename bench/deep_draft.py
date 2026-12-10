"""Deeper readout schedules and native dense-layer diagnostic executors."""
from dataclasses import dataclass
import math
import torch

from bench.ifm_loopspec import Branch,IfmLoopModel,IfmExecutor,pipeline


@dataclass(frozen=True)
class ReadoutSchedule:
    stages:int
    first:int
    second:int|None=None

    def __post_init__(self):
        if not 0<self.first<self.stages:raise ValueError('Draft must precede target')
        if self.second is not None and not self.first<self.second<self.stages:
            raise ValueError('Second draft must follow first and precede target')

    @property
    def step_size(self):return math.gcd(self.stages,math.gcd(self.first,self.second or self.stages))
    @property
    def proposal_stage(self):return self.first-1
    @property
    def second_stage(self):return None if self.second is None else self.second-1
    @property
    def endpoint_kinds(self):
        ends={self.proposal_stage:'q1',self.stages-1:'final'}
        if self.second is not None:ends[self.second_stage]='q2'
        return ends
    @property
    def max_rows(self):
        # A conservative full binary-tree bound on children born before a
        # root reaches target. This only bounds dict rows; no bank is allocated.
        return 2**(math.ceil(self.stages/self.first)+2)-1


@torch.inference_mode()
def speculate(model,ids,budget,first,second=None):
    schedule=ReadoutSchedule(model.depth,first,second)
    readouts=tuple(sorted({first,second or first,model.depth}))
    initial=int(model.prefill(ids,readouts=readouts)[model.depth].argmax())
    executor=IfmExecutor(model,schedule)
    return pipeline.continue_pipelined(initial,budget,executor),executor


class SlotCache:
    """Give one native attention layer an immutable parent and a fresh KV slot."""
    def __init__(self,owner,cache,parent,key,position,prefill=False):
        self.owner,self.cache,self.parent,self.key,self.position,self.prefill=owner,cache,parent,key,position,prefill
    def update(self,k,v,slot,*args,**kwargs):
        if not self.prefill:
            previous=None if self.parent is None else self.parent.cache.get(self.key)
            if previous is None:previous=self.owner.base[self.key]
            pk,pv=previous;assert pk.shape[-2]==self.position
            k=torch.cat((pk,k),dim=-2);v=torch.cat((pv,v),dim=-2)
        self.cache[self.key]=(k,v)
        return k,v
    def get_seq_length(self,*args,**kwargs):return self.position


class DenseLoopModel(IfmLoopModel):
    """Use the checkpoint's original dense blocks, norm, injection and RoPE."""
    def __init__(self,runtime,kind):
        self.runtime,self.model,self.tokenizer=runtime,runtime.model,runtime.tokenizer
        self.kind=kind;self.device=next(self.model.parameters()).device
        self.depth=32 if kind=='huginn' else 4
        self.readout_depths=tuple(sorted({self.depth//4,self.depth//2,3*self.depth//4,self.depth}))
        self.base={}
        if kind=='huginn':
            self.start=len(self.model.transformer.prelude)
            self.ncore=len(self.model.transformer.core_block)
        else:self.start=0;self.ncore=len(self.model.model.layers)

    def block(self,hidden,physical,branch,key,prefill=False,role='core',step=0):
        position=branch.position;length=hidden.shape[1]
        cache=SlotCache(self,branch.cache,branch.parent,key,position,prefill)
        if self.kind=='huginn':
            blocks=getattr(self.model.transformer,dict(pre='prelude',core='core_block',post='coda')[role])
            native_slot=(physical if role=='pre' else self.start+step*self.ncore+physical if role=='core' else -physical-1)
            return blocks[physical](hidden,self.model.freqs_cis[:,position:position+length],
                torch.tensor(native_slot),None,cache)
        positions=torch.arange(position,position+length,device=self.device)
        embeddings=self.model.model.rotary_emb(hidden,positions.unsqueeze(0))
        mask=None
        if length>1:
            mask=torch.full((length,position+length),float('-inf'),device=self.device,dtype=hidden.dtype)
            mask=mask.triu(diagonal=position+1)[None,None]
        return self.model.model.layers[physical](hidden,attention_mask=mask,position_ids=positions.unsqueeze(0),
            past_key_value=cache,use_cache=True,cache_position=positions,position_embeddings=embeddings,current_ut=step)

    def prepare(self,tokens,position,parent,prefill=False):
        branch=Branch(parent,position)
        if self.kind=='huginn':
            hidden=self.model.transformer.wte(tokens)*self.model.emb_scale
            for i in range(self.start):hidden=self.block(hidden,i,branch,('pre',i),prefill,'pre')
            branch.injected=hidden
            branch.hidden=self.runtime.initial_bank[:,position:position+tokens.shape[1]].clone()
        else:branch.hidden=self.model.model.embed_tokens(tokens)
        return branch

    def initialize(self,token,position,parent):
        return self.prepare(torch.tensor([[token]],device=self.device),position,parent)

    def advance(self,branch,step,prefill=False):
        hidden=branch.hidden
        if self.kind=='huginn':
            hidden=self.model._maybe_inject_noise(hidden,step)
            hidden=self.model.transformer.adapter(torch.cat((hidden,branch.injected),dim=-1))
        for i in range(self.ncore):hidden=self.block(hidden,i,branch,('core',step,i),prefill,'core',step)
        if self.kind!='huginn':hidden=self.model.model.norm(hidden)
        branch.hidden=hidden

    def recur(self,branch,step):self.advance(branch,step)

    def logits(self,branch,depth,prefill=False):
        hidden=branch.hidden
        if self.kind=='huginn':
            hidden=self.model.transformer.ln_f(hidden)
            for i in range(len(self.model.transformer.coda)):
                hidden=self.block(hidden,i,branch,('post',depth,i),prefill,'post')
            hidden=self.model.transformer.ln_f(hidden)
        return self.model.lm_head(hidden)[0,-1]

    def readout(self,branch,depth):return self.logits(branch,depth)

    @torch.inference_mode()
    def prefill(self,ids,readouts=None):
        self.base={};self.length=len(ids)
        if readouts is None:readouts=self.readout_depths
        branch=self.prepare(torch.tensor([ids],device=self.device),0,None,True)
        logits={}
        for step in range(self.depth):
            self.advance(branch,step,True)
            if step+1 in readouts:logits[step+1]=self.logits(branch,step+1,True)
        self.base=branch.cache
        return logits
