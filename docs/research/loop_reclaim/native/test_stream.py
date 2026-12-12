"""Cluster CPU invariants for dirty physical slots, pauses and corrections."""
from collections import Counter
from types import SimpleNamespace
import random
import unittest
from document_stream import serve,POLICIES,minimum_loan,positions,fair_positions
from itertools import combinations_with_replacement, combinations, product
from document_deadline import width,required


def full(inputs):
    return (sum((j+1)*v for j,v in enumerate(inputs))+71)%101


class Clock:
    t=0.
    def read(self):
        return self.t
    def sleep(self,s):
        self.t+=max(s,1.e-8)


class Machine:
    streaming=True
    width=4
    tail=256

    def __init__(self,n,prompts,limits,error,clock):
        self.clock=clock
        self.n=n
        self.batch=SimpleNamespace(suffixes=prompts)
        self.err=error
        self.ref=[]
        self.modes=[full(p)+(i%2) for i,p in enumerate(prompts)]
        self.cache={}
        self.owner={}
        for p,limit in zip(prompts,limits):
            seq=p[:]
            for _ in range(limit):
                seq.append(full(seq))
            self.ref.append(seq[len(p):])

    def reset_stats(self):
        self.calls,self.counts=Counter(),Counter()

    def bind(self,mapping):
        self.owner.update(mapping)

    def run(self,stage,rows):
        self.clock.sleep(.001)
        self.counts[stage]+=len(rows)
        self.calls[stage]+=1
        assert 0<len(rows)<=4*self.n
        out=[]
        for slot,pos,tok,layer in rows:
            req=self.owner[slot]
            key=(slot,pos)
            history=[self.cache[slot,j] for j in range(1,pos)]
            assert all(e[0]==req for e in history)
            if stage=="pre":
                self.cache[key]=[req,tok,0,False]
                continue
            item=self.cache[key]
            assert item[:2]==[req,tok]
            if stage=="core":
                assert layer==2+item[2]*16
                item[2]+=1
                assert all(e[2]>=item[2] for e in history)
                continue
            assert layer==130 and item[2] in (2,4,6,8)
            mask=getattr(self,"head_skip",{}).get((slot,pos),0)
            if mask:
                assert item[2]==6 and mask==pos-1
            assert all(e[3] for e in history[mask:])
            if item[2]==8:
                assert all(e[2]==8 for e in history)
            item[3]=True
            pred=full([e[1] for e in history]+[tok])
            wrong=self.err and item[2]<8 and (req+item[2]+pos)%self.err==0
            out.append(pred+int(bool(wrong)))
        return out


class Checks(unittest.TestCase):
    def verify(self,n,seed,err,step):
        rng=random.Random(seed)
        prompts=[[rng.randrange(100) for _ in range(rng.randint(1,29))] for _ in range(n*3+3)]
        limits=[rng.randint(2,15) for _ in prompts]
        clock=Clock()
        engine=Machine(n,prompts,limits,err,clock)
        traces=[]
        for method in POLICIES:
            result=serve(engine,[i*step for i in range(len(prompts))],limits,method,
                         clock=clock.read,wait=clock.sleep)
            self.assertEqual(result["tokens"],engine.ref)
            self.assertEqual(sum(row[8] for row in result["ticks"]),sum(limits))
            self.assertEqual(sum(row[2] for row in result["ticks"]),len(prompts))
            self.assertEqual(len(set(result["used"])),n)
            traces.append(result)
        return traces

    def test_mismatch_and_reuse(self):
        for case in [(3,1234,1,0),(4,0,3,1),(8,101,7,9),(12,2,5,0)]:
            self.verify(*case)

    def test_progress_retained(self):
        traces=self.verify(7,456,0,0)
        self.assertTrue(any(r["stats"].get("accepted_held",0)>0 for r in traces))
        self.assertTrue(any(r["stats"].get("overlap_chunks",0)>0 for r in traces))
        self.assertTrue(any(r["stats"].get("evicted",0)>0 for r in traces))

    def test_minimum_loan(self):
        def horizon(state,k):
            return max(max(4-y for y in state),(sum(4-y for y in state)+k-1)//k)
        for size in range(1,10):
            for seq in combinations_with_replacement(range(4),size):
                state=seq[::-1]
                for free in range(1,size+1):
                    extra=minimum_loan(state,free)
                    bound=horizon(state,free)
                    valid=[]
                    for inc in range(1,size-free+1):
                        subset=positions(state,0,free+inc,True)
                        after=[x+int(i in subset) for i,x in enumerate(state)]
                        if 1+horizon(after,free)<bound:
                            valid.append(inc)
                    if valid:
                        self.assertEqual(extra,min(valid))
                    else:
                        self.assertEqual(extra,0)

    def test_causal_order(self):
        for size in range(1,10):
            for seq in combinations_with_replacement(range(5),size):
                state=seq[::-1]
                done=state.count(4)
                for n in range(size-done+1):
                    for selected in (fair_positions(state,done,n),positions(state,done,n,True),
                                     positions(state,done,n,False)):
                        after=[x+(i in selected) for i,x in enumerate(state)]
                        self.assertEqual(len(set(selected)),n)
                        self.assertEqual(after,sorted(after,reverse=True))
                        self.assertLessEqual(max(after),4)

    def test_overlap_launch(self):
        for method in ("late","late_free","mode24"):
            for err in (0,1,3):
                clock=Clock()
                engine=Machine(4,[[1,2,3],[1,3],[3,4],[4,1]],[9]*4,err,clock)
                r=serve(engine,[0]*4,[9]*4,method,clock=clock.read,wait=clock.sleep)
                self.assertEqual(engine.ref,r["tokens"])
                self.assertEqual(r["stats"]["early_tried"],4)
                stamps={t[0]:i for i,t in enumerate(r["ticks"])}
                reduced=sum(stamps[ts[1]]-stamps[ts[0]]==3 for ts in r["times"])
                self.assertEqual(reduced,r["stats"].get("early_kept",0))
                self.assertEqual(len(engine.head_skip),0)

    def test_forecast(self):
        for n in range(1,5):
            for ds in combinations(range(4),n):
                initial=ds[::-1]
                for length in range(n,n+8):
                    left=length
                    path=list(initial)
                    for t in range(18):
                        self.assertEqual(width(length,initial,t),len(path))
                        path=[d+1 for d in path]
                        if path and path[0]==4:
                            left-=1
                            path.pop(0)
                        if len(path)<left:
                            path.append(0)

    def test_pressure(self):
        for d in product(range(5),repeat=4):
            if not sum(d):
                continue
            rows=[h for h,c in enumerate(reversed(d)) for _ in range(c)]
            jobs=[4-i for i in rows]
            for capacity in ((1,7,3),(9,1,2,0),(0,0),(),(6,)*7):
                expected=max([0]+[sum(jobs[:k])-sum(min(n,k) for n in capacity)
                                  for k in range(1,len(rows)+1)])
                self.assertEqual(required([0,*d],capacity),expected)

    def test_no_queued_requests(self):
        clock=Clock()
        m=Machine(4,[[1,7],[4],[83,6]],[9,2,10],2,clock)
        row=serve(m,[0,500,1200],[9,2,10],"two",slots=1,clock=clock.read,wait=clock.sleep)
        self.assertEqual(m.ref,row["tokens"])
        self.assertGreater(row["ms"],1200)


if __name__=="__main__":
    unittest.main()
