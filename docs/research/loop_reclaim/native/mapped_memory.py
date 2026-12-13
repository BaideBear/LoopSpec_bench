"""Reassign mapped recurrent bands and swap private lane IDs at a full opening."""
import torch
from traffic_memory import snapshot
from retiring_memory import BorrowPool
from mapped_layout import initial,successor,pages,validate


class MappedPool(BorrowPool):
    def init(self,rs,cfg):
        assert cfg["backed"] and self.e.n==8
        self.layouts=[initial(i) for i in range(8)]
        self.e.lanes=list(range(9))
        self.e.att.pages.copy_(torch.arange(1320,dtype=torch.int32,device="cuda").view(10,132))
        # Each capture run uses at most one staging record per transfer attempt.
        if not hasattr(self,"metadata"):
            self.metadata=torch.empty((256,132),dtype=torch.int32,pin_memory=True)
        super().init(rs,cfg)

    def reset(self):
        super().reset()
        self.maps=[]
        self.advance_log=[]
        self.future={}

    def tail(self,b,r,lane):
        logical=r.idx
        r.idx=lane
        try:
            return snapshot(self.seeds[b],self.e,r,self.rx,False)
        finally:
            r.idx=logical

    def planes(self,b,begin,target,size):
        bank,index=self.history(b)
        source=index*132+begin
        for gpu,host in zip(self.e.att.prefix,bank,strict=True):
            gpu[target:target+size].copy_(host[source:source+size],non_blocking=True)
        return size*self.bpb

    def move(self,i,a,b,k,old,new,spill,early):
        assert not spill and (old is None or not old.path)
        rel,ready=self.pairs[len(self.log)]
        with torch.cuda.stream(self.save):
            rel.record()
        with torch.cuda.stream(self.load):
            self.load.wait_event(rel)
            if k==-1:
                lane=self.e.lanes[i]
                size=self.tail(b,new,lane)
                size+=self.planes(b,0,132*i,2)
                size+=self.planes(b,130,pages(i,self.layouts[i],lane)[-2],2)
            else:
                size=self.planes(b,2+32*k,self.layouts[i][k],32)
            ready.record()
        self.log.append((i,a,b,k,early,0,size,rel,ready))
        return ready

    def stage(self,i,a,j,r):
        assert self.in_buffer is None and r.idx==8 and r.depths()[0]==3
        assert self.masks()[i]==15 and self.recovery is None
        self.donor=(i,a)
        self.next=successor(self.layouts[i])
        lane=self.e.lanes[8]
        entry=pages(i,self.next,lane)
        src=self.metadata[len(self.maps)]
        src.copy_(torch.tensor(entry,dtype=torch.int32))
        self.maps.append([i,a,j,lane,self.layouts[i][:],self.next[:]])
        ev=torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.load):
            self.e.att.pages[lane].copy_(src,non_blocking=True)
            size=self.tail(j,r,lane)
            size+=self.planes(j,98,self.next[3],32)
            size+=self.planes(j,130,entry[-2],2)
            ev.record()
        self.timeline.append((j,size,ev))
        self.in_buffer=j
        self.future={3:ev}

    def follow(self,i,a,j):
        # The donor has exactly one R24 input left and cannot need 0 or 2.
        assert self.donor==(i,a) and self.in_buffer==j and set(self.future)=={3}
        assert {self.next[2],self.next[1]}=={self.layouts[i][0],self.layouts[i][2]}
        with torch.cuda.stream(self.load):
            for k in (2,1):
                ev=torch.cuda.Event(enable_timing=True)
                size=self.planes(j,2+32*k,self.next[k],32)
                if k==1:
                    size+=self.planes(j,0,132*i,2)
                ev.record()
                self.future[k]=ev
                self.advance_log.append((i,a,j,k,size,ev))

    def abort(self,i,a,j):
        assert set(self.future)=={3}
        super().abort(i,a,j)
        self.future={}

    def admit(self,i,a,j,r,order):
        assert self.donor==(i,a) and self.in_buffer==j and r.idx==i
        assert sorted(order)==list(range(4)) and self.masks()[i]==15
        if self.mode=="copy":
            assert self.layouts[i]==initial(i) and self.e.lanes==list(range(9))
            super().admit(i,a,j,r,order)
            self.future={}
            return
        # B's K/V and hidden state remain where they were written. The old
        # private tail and coda become the next staging lane, with no D2D.
        lanes=self.e.lanes
        lanes[i],lanes[8]=lanes[8],lanes[i]
        self.layouts[i]=self.next
        self.issued[i]=list(self.future.items())
        if set(self.future)=={3}:
            start,stop=self.pairs[len(self.log)]
            with torch.cuda.stream(self.load):
                start.record()
                n=self.planes(j,0,132*i,2)
                stop.record()
            self.log.append((i,a,j,-1,False,0,n,start,stop))
        else:
            assert set(self.future)=={1,2,3}
        for k in order:
            if k not in self.future:
                self.issued[i].append((k,self.move(i,a,j,k,None,None,False,False)))
        self.in_buffer=None
        self.future={}

    def extra(self):
        return dict(**super().extra(),maps=self.maps,lanes=self.e.lanes[:],layouts=self.layouts,
                    ahead=[[i,a,j,k,n,self.start.elapsed_time(ev)] for i,a,j,k,n,ev in self.advance_log])

    def verify(self,owners):
        # Check the GPU's actual table, then sample both tensors in every layer.
        validate(self.layouts,self.e.lanes)
        table=self.e.att.pages.cpu().tolist()
        for i,b in enumerate(owners):
            lane=self.e.lanes[i]
            assert table[lane]==pages(i,self.layouts[i],lane)
            index=torch.tensor(table[lane],device="cuda",dtype=torch.long)
            bank,j=self.history(b)
            for gpu,host in zip(self.e.att.prefix,bank,strict=True):
                got=gpu[:,::9,::127,::17].index_select(0,index).cpu()
                assert torch.equal(got,host[j*132:j*132+132,::9,::127,::17])
