"""Huginn with ten private causal tails and 36 individually mapped long KV bands."""
import torch

from document_engine import Engine
from mapped_engine import MappedAttention
from pool_policy import LANES,FRAMES,ends,frame
from traffic_memory import Pool,snapshot


class Attention(MappedAttention):
    def __init__(self,att):
        self.__dict__.update(vars(att))
        assert self.documents==self.nreq==8 and self.last==-1
        self.nreq=LANES
        self.slots=(LANES+1)*self.t
        self.routes=torch.tensor([[i,self.s] for i in range(LANES)]+[[0,1]],device="cuda")
        self.private=[v.new_empty((132*self.slots,55,96)) for v in self.private]
        self.prefix=[]
        for old in att.prefix:
            new=old.new_empty((32*FRAMES+4*LANES,55,self.s,96))
            new[:len(old)].copy_(old)
            self.prefix.append(new)
        self.pages=torch.zeros((LANES+1,132),device="cuda",dtype=torch.int32)
        self.pages[:8].copy_(torch.arange(8*132,device="cuda",dtype=torch.int32).view(8,132))


class BandEngine(Engine):
    def capture(self):
        self.att=Attention(self.att)
        self.states=self.states.new_empty((self.att.slots,5280))
        self.embeds=torch.empty_like(self.states)
        torch.cuda.empty_cache()
        self.online=False
        super().capture()

    def run(self,name,rows):
        if not self.online:
            return super().run(name,rows)
        prev=self.owners
        self.owners=tuple(range(LANES))
        try:
            out=super().run(name,rows)
            if name=="head":
                self.predictions=out
            return out
        finally:
            self.owners=prev


class BandPool(Pool):
    def reset(self):
        self.e.online=True
        self.events=[]
        self.done=0
        self.cache_frame={4*i+d:(i,d) for i in range(8) for d in range(4)}
        self.lanes={i:i for i in range(8)}
        self.metadata=0
        if not hasattr(self,"host_map"):
            self.host_map=torch.empty((1024,LANES,132),pin_memory=True,dtype=torch.int32)
            self.planes=torch.arange(len(self.e.att.prefix[0]),dtype=torch.int32)
            for i in range(LANES):
                a,b=ends(i)
                self.host_map[:,i,:2].copy_(self.planes[a:a+2])
                self.host_map[:,i,130:].copy_(self.planes[b:b+2])
        self.host_map[:,:,2:130].zero_()
        super().reset()

    def _copy(self,j,offset,dst,n):
        bank,index=self.history(j)
        src=132*index+offset
        assert src+n<=len(bank[0]) and dst+n<=len(self.e.att.prefix[0])
        for gpu,cpu in zip(self.e.att.prefix,bank,strict=True):
            gpu[dst:dst+n].copy_(cpu[src:src+n],non_blocking=True)
        return n*self.bpb

    def enter(self,j,r):
        i=r.idx
        a,b=ends(i)
        start,end=self.pairs[len(self.log)]
        with torch.cuda.stream(self.load):
            start.record()
            size=snapshot(self.seeds[j],self.e,r,self.rx,False)
            size+=self._copy(j,0,a,2)+self._copy(j,130,b,2)
            end.record()
        self.lanes[i]=j
        self.log.append((j,-1,i,size,start,end))

    def push(self,j,d,slot):
        start,end=self.pairs[len(self.log)]
        with torch.cuda.stream(self.load):
            start.record()
            size=self._copy(j,2+32*d,frame(slot),32)
            end.record()
        self.cache_frame[slot]=(j,d)
        self.log.append((j,d,slot,size,start,end))
        self.events.append(end)

    def ready(self):
        while self.done<len(self.events) and self.events[self.done].query():
            self.done+=1
        return self.done

    def wait(self):
        assert self.done<len(self.events)
        self.events[self.done].synchronize()

    def publish(self,rows,cache):
        # Pass the true depth to RoPE, the state bank and private KV.
        # Only long-history reads follow the per-graph indirection table.
        table=self.host_map[self.metadata]
        self.metadata+=1
        for j,i,path,k in rows:
            assert self.lanes[i]==j
            for d in path[:k]:
                slot=cache.owner[j,d]
                assert self.cache_frame[slot]==(j,d) and cache.loaded[j,d]<self.done
                start=frame(slot)
                table[i,2+32*d:34+32*d].copy_(self.planes[start:start+32])
        self.e.att.pages[:LANES].copy_(table,non_blocking=True)

    def results(self):
        return [[*x,self.start.elapsed_time(a),self.start.elapsed_time(b)] for *x,a,b in self.log]

    def verify(self,row):
        assert self.metadata==len(row["preds"])
        assert torch.equal(self.e.att.pages[:LANES].cpu(),self.host_map[self.metadata-1])
        def sample(j,offset,dst,n):
            bank,index=self.history(j)
            src=index*132+offset
            for gpu,cpu in zip(self.e.att.prefix,bank,strict=True):
                assert torch.equal(gpu[dst:dst+n,::9,::127,::17].cpu(),cpu[src:src+n,::9,::127,::17])
        for slot,(j,d) in self.cache_frame.items():
            sample(j,2+32*d,frame(slot),32)
        for i,j in self.lanes.items():
            a,b=ends(i)
            sample(j,0,a,2)
            sample(j,130,b,2)
        row["checked"]=True
