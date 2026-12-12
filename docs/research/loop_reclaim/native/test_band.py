"""CPU tests for a single temporary R24 row and nonpreemptive handoff."""
from collections import Counter
from copy import deepcopy
import unittest

from band import MODES,serve
from audit_band import check_staged
from audit_rotation import payload
from frontier import Node,Stream,step
from traffic import profile,setup
from test_traffic import Clock,FakePool,SlowerSteps


class FakeBand(FakePool):
    def reset(self):
        super().reset()
        self.in_buffer=None
        self.origin=self.e.clock.read()
        self.unit=1536*21120
        self.prefetch=[]
        self.d2d=[]
        self.promoted=[]

    def stage(self,j,r):
        assert self.in_buffer is None and r.idx==self.cap
        self.in_buffer=j
        self.e.bind({self.cap:j})
        for p,v in self.banks[j].items():
            self.e.cache[self.cap,p]=deepcopy(v)
        self.done=self.prepared=max(self.e.clock.read(),self.done)+.029

        self.prefetch.append([j,34*self.unit+payload(len(r.outputs),r.depths()),self.ms(self.done)])

    def ms(self,t):
        return 1000*(t-self.origin)

    def available(self):
        return self.in_buffer is not None and self.prepared<=self.e.clock.read()

    def admit(self,i,a,j,r,order):
        assert self.in_buffer==j and self.prefix[i]==a
        self.in_buffer=None
        self.promoted.append(j)
        self.d2d.append([i,j,34*self.unit+133*64*21120])
        self.banks[j]={p:deepcopy(v) for (slot,p),v in self.e.cache.items() if slot==self.cap}
        self.switch(i,a,j,None,r,order)

    def switch(self,i,a,b,old,new,order,action=None):
        assert self.masks()[i]==15 and a==self.prefix[i]
        assert old is None or not old.path
        self.prefix[i]=b
        self.e.bind({i:b})
        for p,v in self.banks[b].items():
            self.e.cache[i,p]=deepcopy(v)
        self.done=max(self.e.clock.read(),self.done)
        partial=old is None
        self.events[i]=[]
        start=self.ms(self.done)
        self.done+=.001
        size=2*self.unit if partial else 4*self.unit+payload(len(new.outputs),new.depths())
        self.log.append([i,a,b,-1,False,0,size,start,self.ms(self.done)])
        if partial:
            self.events[i].append((3,self.done))
        for k in order:
            if partial and k==3:
                continue
            start=self.ms(self.done)
            self.done+=.021
            self.log.append([i,a,b,k,False,0,32*self.unit,start,self.ms(self.done)])
            self.events[i].append((k,self.done))

    def results(self):
        return self.log

    def extra(self):
        assert self.in_buffer is None
        return dict(promoted=self.promoted,prefetch=self.prefetch,d2d=self.d2d)


class Checks(unittest.TestCase):
    def test_reserved(self):
        stats=Counter()
        for seed,err in ((117,0),(120,6),(121,8)):
            n=24 if seed<121 else 48
            cfg=dict(length=1536,tick_ms=40,copy_ms=100,initial=8,hot=2,cap=8,backed=True)
            prompts=[[100+j] for j in range(n)]
            e=SlowerSteps(8,prompts,[60]*n,err,Clock())
            e.reset_stats()
            rs=[Stream(j%8,60,[Node(p[0])]) for j,p in enumerate(prompts)]
            banks={}
            for start in reversed(range(0,n,8)):
                e.bind({i:start+i for i in range(8)})
                batch=rs[start:start+8]
                for _ in range(12):
                    step(e,batch,[len(r.path) for r in batch],Counter(),e.clock.read)
                for j in range(start,start+8):
                    banks[j]=deepcopy({p:v for (i,p),v in e.cache.items() if i==j%8})
            for j in range(9,n,4):
                rs[j].path=[Node(rs[j].outputs[-1])]
            arrivals,work=profile(seed,n,8,2,"burst")
            late=arrivals[:16]+[at+750 for at in arrivals[16:]]
            for mode in MODES:
                traces=[]
                for plan in (arrivals,late):
                    m=deepcopy(e)
                    tx=FakeBand(m,deepcopy(banks),cfg)
                    state=setup(rs,work)
                    out=serve(m,tx,state,cfg,mode,plan,m.clock.read,m.clock.sleep)
                    d=dict(cfg=cfg,work=work,arrivals=plan,base=[r.outputs for r in rs],
                           initial=[r.depths() for r in rs])
                    check_staged(d,out)
                    if tx.d2d:
                        tx.d2d[0][-1]+=1
                        with self.assertRaises(AssertionError):
                            check_staged(d,out)
                        tx.d2d[0][-1]-=1
                    self.assertEqual(out["final"],tx.prefix)
                    self.assertEqual(len(set(out["promoted"])),len(out["promoted"]))
                    for j,r in enumerate(state):
                        self.assertEqual(r.outputs,e.ref[j][:r.limit])
                        self.assertEqual(len(r.sent),work[j])
                        self.assertGreaterEqual(r.sent[0],plan[j])
                    for now,changes,_,_,masks,rows,end in out["events"]:
                        self.assertLessEqual(sum(r[2] for r in rows),32)
                        for slot,path,k in rows:
                            if slot==8:
                                self.assertTrue(mode.startswith(("spare","trim")))
                                self.assertEqual((path[0],k),(3,1))
                    traces.append([x for x in out["events"] if x[0]<arrivals[16]])
                    stats[mode]+=out["stats"].get("early",0)
                    stats["deferred"]+=out["stats"].get("deferred",0)
                self.assertEqual(*traces)
        self.assertGreater(stats["deferred"],0)
        for mode in ("trim","spare","spare_all","trim_all"):
            self.assertGreater(stats[mode],0,(mode,stats))


if __name__=="__main__":
    unittest.main()
