"""In-place activation staging in unpublished V frames, with serial projection groups."""
from queue import Queue
from threading import Thread
import torch

from folded_kv import project
from pool_policy import frame
from pulse_gate import Gate
from pulse_policy import decision,CHUNK
from pulse_runtime import serve
from weave_device import Restores
from weave_policy import BYTES


class Split(Restores):
    def workspace(self):
        # Preserve the old staging allocation in every arm, even when idle.
        super().workspace()
        self.group_times=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                          for _ in range(1024)]
        self.arrived=[torch.cuda.Event(enable_timing=True) for _ in self.group_times]

    def reset(self):
        self.gate=Gate()
        self.work=Queue()
        self.fault=None
        self.reserved={}
        self.groups=[]
        self.next_group=0
        super().reset()
        if self.arm!="serial":
            self.worker=Thread(target=self.consume,daemon=True)
            self.worker.start()

    def boundary(self,now,rows,marked,left,at,waiting):
        g=self.gate
        g.begin(*decision(self.arm,self.seed,len(g.trace),now,rows,marked,left,at,waiting))

    @torch.inference_mode()
    def submit(self,j,d,slot,arg):
        if d==-1 or self.arm=="serial":
            return super().submit(j,d,slot,arg)
        src,=self.source[j,d]
        assert src.nbytes==BYTES//2
        off=frame(slot)
        dst=[x[off:off+32] for x in self.e.att.prefix]
        # At this point no current graph may read this slot. A retired
        # request might still have a pending (never read) projection.
        prior=self.reserved.get(slot)
        self.reserved[slot]=arg
        start,end=self.pairs[len(self.log)]
        with torch.cuda.stream(self.load):
            if prior is not None:
                if not prior.sent.wait(4):
                    raise TimeoutError("missing projection fence on frame reuse")
                self.load.wait_event(prior.event)
            v=dst[1].view_as(src)
            start.record()
            for a in range(0,32,CHUNK):
                idx=self.next_group
                self.next_group+=1
                copied=self.arrived[idx]
                v[a:a+CHUNK].copy_(src[a:a+CHUNK],non_blocking=True)
                copied.record()
                self.work.put((idx,j,d,a,v,dst,arg))
            end.record()
        self.log.append((j,d,slot,src.nbytes,start,end))
        return src.nbytes

    @torch.inference_mode()
    def consume(self):
        try:
            with torch.cuda.stream(self.save):
                while (item:=self.work.get()) is not None:
                    idx,j,d,a,v,dst,ticket=item
                    assert idx==len(self.groups)
                    if idx>=2:
                        self.group_times[idx-2][1].synchronize()
                    # Do not spend a grant on data that is not on the GPU.
                    self.arrived[idx].synchronize()
                    self.gate.grant(j,d,a)
                    begin,end=self.group_times[idx]
                    begin.record()
                    for k in range(a,a+CHUNK):
                        # Linear reads the entire layer into a separate
                        # tensor before the same stream overwrites that V.
                        project(self.e.tr.core_block[k%4].attn,v[k:k+1],self.freq,dst,k,False)
                    end.record()
                    self.groups.append((idx,j,d,a))
                    if a+CHUNK==32:
                        ticket.publish(end)
        except BaseException as exc:
            self.fault=exc

    def ready(self):
        if self.fault:
            raise RuntimeError("projection worker failed") from self.fault
        return super().ready()

    def finish(self):
        self.gate.begin(-1,[])
        self.feed.finish()
        if self.arm!="serial":
            self.work.put(None)
            self.worker.join(5)
            assert not self.worker.is_alive()
            if self.fault:
                raise RuntimeError("projection worker failed") from self.fault
            assert self.next_group==len(self.groups)
        from pool_memory import BandPool
        BandPool.finish(self)

    def report(self,origin):
        def host(t):
            return (t-origin)*1000
        def device(ev):
            return self.start.elapsed_time(ev)
        g=self.gate
        return dict(boundaries=[[host(t),b,r,count] for t,b,r,count in g.trace],
            grants=[[j,d,a,epoch,host(t),host(u),blocked] for j,d,a,epoch,t,u,blocked in g.grants],
            projections=[[j,d,a,device(self.arrived[idx]),*map(device,self.group_times[idx])]
                         for idx,j,d,a in self.groups])


def measure(e,tx,rs,cfg,key,timeline,activations):
    tx.arm=key
    tx.seed=cfg["seed"]
    tx.rate=cfg["rate"]
    bits=tx.select("all",[r.depths() for r in rs],cfg["seed"],activations)
    torch.cuda.reset_peak_memory_stats()
    before=torch.cuda.memory_allocated()
    row=serve(e,tx,rs,cfg,"blind9",timeline)
    row.update(policy="all",schedule=key,rate=tx.rate,masks=bits,before=before,
               peak=torch.cuda.max_memory_allocated(),
               issues=[[(t-row["origin"])*1000 for t in entry[:3]]+[entry[3]] for entry in tx.feed.log],
               **tx.report(row["origin"]))
    assert len(row["transfers"])==5*(len(rs)-8) and not row["reloads"]
    return row
