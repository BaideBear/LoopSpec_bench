"""CPU tests for rotating a temporary band among multiple early deliveries."""
from collections import Counter
from copy import deepcopy
import unittest

from relay import JOINT,MODES,serve,fits,latency
from test_band import FakeBand
from audit_band import check_staged
from audit_rotation import payload
from frontier import Node,Stream,step
from traffic import profile,setup
from test_traffic import Clock,SlowerSteps


class FakeRelay(FakeBand):
    def reset(self):
        super().reset()
        self.displaced=[]

    def displace(self,j,r):
        assert self.in_buffer==j and r.idx==self.cap and len(r.sent)==1
        self.banks[j]={p:deepcopy(v) for (slot,p),v in self.e.cache.items() if slot==self.cap}
        start=max(self.done,self.e.clock.read())
        self.done=start+.002
        self.displaced.append([j,payload(len(r.outputs),r.depths()),self.ms(start),self.ms(self.done)])
        self.in_buffer=None

    def extra(self):
        return dict(**super().extra(),displaced=self.displaced)


class Checks(unittest.TestCase):
    def test_guard(self):
        self.assertTrue(latency(0,40,100)>latency(2,40,100))
        self.assertTrue(fits(300,40,100,[(9,3),(10,3)],{4:(840,2)}))
        self.assertFalse(fits(300,40,100,[(9,3),(10,3)],{4:(840,0)}))
        self.assertFalse(fits(300,40,100,[(9,3)],{4:(840,2)}))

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
                    tx=FakeRelay(m,deepcopy(banks),cfg)
                    state=setup(rs,work)
                    out=serve(m,tx,state,cfg,mode,plan,m.clock.read,m.clock.sleep)
                    d=dict(cfg=cfg,work=work,arrivals=plan,base=[r.outputs for r in rs],
                           initial=[r.depths() for r in rs])
                    check_staged(d,out)
                    if out.get("decisions"):
                        decision=out["decisions"][0]
                        saved=decision[2]
                        decision[2]="wrong"
                        with self.assertRaises(AssertionError):
                            check_staged(d,out)
                        decision[2]=saved
                        for _,j,action in out["decisions"]:
                            stats[mode+"_"+action]+=1
                    if tx.displaced:
                        tx.displaced[0][1]+=1
                        with self.assertRaises(AssertionError):
                            check_staged(d,out)
                        tx.displaced[0][1]-=1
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
                                self.assertIn(mode,MODES)
                                self.assertEqual((path[0],k),(3,1))
                    traces.append([x for x in out["events"] if x[0]<arrivals[16]])
                    stats[mode]+=out["stats"].get("early",0)
                    stats[mode+"_rotate"]+=len(tx.displaced)+out["stats"].get("clean_reuse",0)
                    stats[mode+"_joint"]+=out["stats"].get("joint",0)
                self.assertEqual(*traces)
        for key in ("next_graph_delay","ticket_reserve","on_admit_reserve"):
            self.assertGreater(stats[key],0,(key,stats))
        for mode in MODES:
            if mode=="ticket":
                self.assertEqual(stats[mode],0)
            else:
                self.assertGreater(stats[mode],0,(mode,stats))
            if mode in JOINT:
                self.assertGreater(stats[mode+"_joint"],0,(mode,stats))
            if mode=="one_normal":
                self.assertEqual(stats[mode+"_rotate"],0)
            else:
                self.assertGreater(stats[mode+"_rotate"],0,(mode,stats))


if __name__=="__main__":
    unittest.main()
