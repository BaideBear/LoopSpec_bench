"""n33 CPU checks: relocating live chains and wall-clock admissions."""
from collections import Counter
from copy import deepcopy
from itertools import product
import unittest

from traffic_reserve import forecast,priority,MODES as RESERVE
from frontier import Node,Stream,step
from test_stream import Clock,Machine
from traffic import window_pressure,visit_first,FIRST,permit,settings,checkpoints,waiting_key,RENEW,VISITS,SCHED,RESTORE,profile,setup,serve


class SlowerSteps(Machine):
    def run(self,stage,rows):
        self.clock.sleep(.009)
        return super().run(stage,rows)


class FakePool:
    def __init__(self,e,banks,cfg):
        self.e=e
        self.banks=banks
        self.cap=cfg["cap"]
        self.unbacked=set(range(cfg["initial"])) if not cfg["backed"] else set()
        self.early={}
        self.prefix=[i if i<cfg["initial"] else -1 for i in range(self.cap)]
        self.log=[]

    def reset(self):
        self.done=self.e.clock.read()
        self.events=[[] for _ in self.prefix]

    def masks(self):
        t=self.e.clock.read()
        return [sum(1<<k for k,w in ev if w<=t) if ev else 15 for ev in self.events]

    def can_offer(self,a):
        return a not in self.unbacked

    def offer(self,i,a,b,bands):
        assert self.can_offer(a) and a==self.prefix[i] and self.masks()[i]==15
        self.early[i]=(a,b,bands)
        self.done=max(self.done,self.e.clock.read())+.003*len(bands)

    def switch(self,i,a,b,old,new,order,action=None):
        assert self.masks()[i]==(sum(1<<k for k in self.loan) if action in ("return","next") else 15) and a==self.prefix[i]
        if a>=0 and old.path:
            self.banks[a]=deepcopy({p:v for (s,p),v in self.e.cache.items() if s==i})
        self.unbacked.discard(a)
        self.log.append((i,a,b))
        self.prefix[i]=b
        self.e.bind({i:b})
        for p,v in self.banks[b].items():
            self.e.cache[i,p]=deepcopy(v)
        for j,d in enumerate(new.depths()):
            key=(i,1+len(new.outputs)+j)
            if d:
                assert self.e.cache[key][2]==2*d
            else:
                self.e.cache[key]=[-1,-1,-1,False]
        u,v,moved=self.early.pop(i,(a,b,[]))
        assert (a,b)==(u,v)
        self.done=max(self.done,self.e.clock.read())+.001
        self.events[i]=[(k,self.done) for k in moved]
        if action=="return":
            self.events[i].extend((k,self.done) for k in range(4) if k not in self.loan)
        for k in (self.loan if action else order):
            if k not in moved:
                self.done+=.003
                self.events[i].append((k,self.done))

    def promote(self,i,a,b):
        assert self.prefix[i]==b and self.masks()[i]==8 and self.loan==[3]
        self.done=max(self.done,self.e.clock.read())
        for k in (2,0,1):
            self.done+=.003
            self.events[i].append((k,self.done))

    def wait(self):
        t=self.e.clock.read()
        self.e.clock.sleep(min(w for ev in self.events for _,w in ev if w>t)-t+1e-7)

    def finish(self):
        assert not self.early
        self.e.clock.sleep(self.done-self.e.clock.read())

    def results(self):
        return self.log


class Check(unittest.TestCase):
    def test_reservation(self):
        rs=[Stream(i,12,[Node(2,depth=6)]) for i in range(4)]
        for r in rs[:2]:
            r.limit=20
        # Both candidates are too far from freeing a full slot.
        self.assertFalse(forecast(rs,[0,1],0,[],200,40,100))
        rs[1].limit=5
        self.assertTrue(forecast(rs,[0,1],0,[],200,40,100))
        # One pending second delivery already needs that slot.
        rs[2].sent=[100]
        self.assertFalse(forecast(rs,[0,1],0,[2],200,40,100))
        rs[0].limit=6
        self.assertTrue(forecast(rs,[0,1],0,[2],200,40,100))
        # When the pending root was rejected, budget 4 ticks in place of 1.
        rs[2].sent=[100]
        self.assertTrue(forecast(rs,[0,1],0,[2],450,40,100))
        rs[2].path=[Node(2,depth=0)]
        self.assertFalse(forecast(rs,[0,1],0,[2],450,40,100))
        order=lambda j:priority(j,rs,[0,0,50,0],450,40,100,"reserve")
        self.assertLess(order(2),order(3))

    def test_aged_priority(self):
        rs=[Stream(j,12,[Node(2,depth=6)]) for j in range(2)]
        rs[1].sent=[1160]
        key=lambda j,guard:priority(j,rs,[0,880],1320,40,100,guard)
        self.assertLess(key(0,"reserve"),key(1,"reserve"))
        self.assertLess(key(1,"pledge"),key(0,"pledge"))
        with self.assertRaises(ValueError):
            settings("sany+wholecost@3/path")

    def test_windows(self):
        a=(8,0,3)
        b=(9,0,3)
        # Allow one last root to start early. A solitary R24 and an R0
        # have zero marginal saving; a second R24 makes the split useful.
        self.assertFalse(window_pressure(8,[a],490,40,100))
        self.assertFalse(window_pressure(8,[a,(9,0,0)],490,40,100))
        self.assertTrue(window_pressure(8,[a,b],340,40,100))
        self.assertFalse(window_pressure(8,[a,b],340,40,50))
        self.assertFalse(window_pressure(8,[a,(9,330,3)],340,40,100))
        with self.assertRaises(AssertionError):
            window_pressure(8,[a,(9,341,3)],340,40,100)
        cfg=dict(initial=8,tick_ms=40,copy_ms=100)
        rs=[Stream(i,12,[Node(2,depth=6)]) for i in range(10)]
        owners=list(range(8))
        def decision(at):
            return visit_first(8,rs,owners,{},[0]*9+[at],340,cfg,"win")
        self.assertTrue(decision(0))
        self.assertFalse(decision(341))
        self.assertFalse(decision(9999))
        rs[9].sent=[318]
        self.assertFalse(decision(0))

    def test_limits(self):
        self.assertEqual(settings("sany+cap@3/path"),("sany","path",3,"cap"))
        self.assertEqual(settings("urgent/path"),("urgent","path",4,""))
        for name in ("urgent@0/path","sany+cap/path","urgent+cap@3/path","sany@5/page"):
            with self.assertRaises(ValueError):
                settings(name)
        for q in range(2,7):
            self.assertTrue(permit("cap",q,0,2*q+1))
            self.assertFalse(permit("cap",q,1,2*q+1))
            self.assertFalse(permit("cap",q,0,2*q))
            self.assertTrue(permit("tail",q,1,2*q+1))
            self.assertTrue(permit("once",q,0,2*q))

    def test_checkpoints(self):
        c=dict(seed=20,n=12,initial=8,warm=12)
        self.assertEqual(checkpoints(c),([12]*24,[]))
        stops,empty=checkpoints(dict(c,stagger=True,committed=4))
        self.assertTrue(4<=min(stops)<max(stops)<=12)
        self.assertTrue(len(empty)==len(set(empty))==4 and min(empty)>=8)
        self.assertEqual(stops,checkpoints(dict(c,stagger=True))[0])
        self.assertEqual(empty,checkpoints(dict(c,committed=4))[1])

    def test_order(self):
        cfg=dict(tick_ms=40)
        rs=[Stream(j,12,[Node(2,depth=k)]) for j,k in enumerate([6,2,4])]
        for j,r in enumerate(rs):
            r.sent=[100+30*j]
        def ordering(mode):
            return sorted(range(3),key=lambda j:waiting_key(j,cfg,mode,[0]*3,rs))
        self.assertEqual(ordering("urgent"),[0,1,2])
        for mode in ("slack","srenew","sfull","sany","sanyfull"):
            self.assertEqual(ordering(mode),[1,0,2])

    def test_pool(self):
        n=6
        init=4
        swaps=set()
        exercised=set()
        repeated=set()
        pairs=set()
        promoted=set()
        second=set()
        rejects=set()
        triggered=set()
        for seed,pattern in enumerate(("burst","spaced","fast","fast","fast","fast","fast")):
            cfg=dict(cap=4+seed%3,initial=init,hot=1,backed=bool(seed%2 or seed==4),tick_ms=40 if seed>=4 else 4,copy_ms=50 if seed>=4 else 12)
            prompt=[[i+77] for i in range(2*n)]
            clock=Clock()
            e=(SlowerSteps if seed>=4 else Machine)(n,prompt,[60]*(2*n),[0,1,4,7,0,0,0][seed],clock)
            e.reset_stats()
            banks={}
            streams=[Stream(i%n,60,[Node(p[0])]) for i,p in enumerate(prompt)]
            for start in (n,0):
                e.bind({i:i+start for i in range(n)})
                subset=streams[start:start+n]
                for _ in range(10):
                    step(e,subset,[len(r.path) for r in subset],Counter(),clock.read)
                for i in range(n):
                    banks[start+i]=deepcopy({p:v for (s,p),v in e.cache.items() if s==i})
            if seed==6:
                # Force an inconsistent guess in all incoming snapshots.
                # Its partial state will be thrown away at R32.
                for b in range(init,2*n):
                    r=streams[b]
                    assert r.depths()[:2]==[3,2]
                    r.path[1].token+=1
                    banks[b][2+len(r.outputs)][1]+=1
            arrivals,work=profile(341+seed,2*n,init,1,pattern)
            arrivals=[round(v/10) for v in arrivals]
            if seed in (2,4,5,6):
                arrivals=[0]*init+[3]*(2*n-init)
            names=[s+"/"+r for s,r in product(SCHED,RESTORE)
                   if s not in VISITS or r==("path" if s in RENEW else "head2")]
            names.extend(f"{s}@{q}/path" for s,q in product(
                ("urgent","slack","sany","sany+cap","sany+once","sany+tail","sanyfull+cap"),range(2,7)))
            names.extend(f"{s}+{g}@3/path" for s,g in product(("sany","sanyfull"),FIRST))
            names.extend(f"{s}+{g}@3/path" for s,g in product(("sany","sanyfull"),RESERVE))
            names.remove("sany+wholecost@3/path")
            names.remove("sany+needfull@3/path")
            for name in names:
                sched,style,q,guard=settings(name)
                engine=deepcopy(e)
                tx=FakePool(engine,deepcopy(banks),cfg)
                rs=setup(streams,work)
                row=serve(engine,tx,rs,cfg,name,arrivals,engine.clock.read,engine.clock.sleep)
                assert row["final"]==tx.prefix
                if any(len(rec)==3 for ev in row["events"] for rec in ev[1]):
                    exercised.add(sched)
                if any(len(rec)==3 and rec[2]=="next" for ev in row["events"] for rec in ev[1]):
                    repeated.add(sched)
                borrowed=Counter()
                loans=set()
                seen=set()
                for start,changes,_,_,masks,rows,_ in row["events"]:
                    for i,b,*tag in changes:
                        if tag in (["visit"],["next"]):
                            loans.add(i)
                            seen.discard(i)
                            if sched in RENEW:
                                done=sum(t<=start for t in rs[b].sent)
                                if done:
                                    self.assertGreaterEqual(done,q)
                                    self.assertNotIn(guard,("gate","front"))
                                else:
                                    self.assertIn(guard,FIRST+RESERVE)
                                    self.assertGreaterEqual(b,init)
                                    triggered.add((sched,guard))
                                if guard in ("once","cap")+FIRST+RESERVE:
                                    self.assertEqual(borrowed[b],0)
                                if done and guard in ("tail","cap","win","all"):
                                    self.assertGreater(work[b]-done,2*q)
                                borrowed[b]+=1
                        if tag==["keep"]:
                            promoted.add(sched)
                        if tag in (["return"],["keep"]):
                            loans.remove(i)
                    for i,p,k in rows:
                        if i in loans and k:
                            if seed==6 and sched in ("two","fulltwo"):
                                self.assertNotIn(i,seen)
                                self.assertEqual(k,2)
                                seen.add(i)
                                rejects.add(sched)
                            if sched in ("two","pairone","fulltwo"):
                                self.assertEqual(masks[i]&12,12)
                                if k==1:
                                    self.assertEqual(p[0],3)
                                    second.add(sched)
                            if sched in ("duo","duoroot"):
                                self.assertEqual(masks[i],12)
                            if k>1:
                                self.assertEqual((k,p[:2]),(2,[3,2]))
                                pairs.add(sched)
                self.assertFalse(loans)
                for i,r in enumerate(rs):
                    self.assertEqual(r.outputs,e.ref[i][:r.limit])
                    self.assertEqual(len(r.sent),work[i])
                    self.assertGreaterEqual(r.sent[0],arrivals[i])
                for i,a,b in row["transfers"]:
                    if a>=0 and b<init and i!=b:
                        swaps.add((i,a,b))
                if sched=="drain":
                    self.assertEqual(len(row["transfers"]),2*n-init)
        self.assertEqual(triggered,set(product(("sany","sanyfull"),FIRST+RESERVE[1:]))-{("sany","wholecost"),("sany","needfull")})
        self.assertEqual(rejects,{"two","fulltwo"})
        self.assertTrue(swaps)
        self.assertEqual(repeated-set(RENEW),{'series','fullseries','duoroot','duo','keep','fullkeep','pairone','two','fulltwo'})
        self.assertEqual(second,{'two','fulltwo'})
        self.assertEqual(promoted,{'keep','fullkeep'})
        self.assertEqual(pairs,{'duo','pairone','two','fulltwo'})
        self.assertEqual(exercised,set(VISITS))


if __name__=="__main__":
    unittest.main()
