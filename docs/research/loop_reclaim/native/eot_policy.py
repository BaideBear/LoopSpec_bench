"""Shorten the storage horizon on a predicted stop. Only R32 can terminate."""
from pool_policy import FRAMES,WIDTH,predict,lookahead,Cache as Base
from lease_policy import dormant
from spend_admit import decide
from eot_inputs import PLAN,STOP
from frontier import step
import random

ARMS=("blind9","nine","hard","suppress","last","seal","free")
LIMIT={k:9 if k in ("blind9","nine") else 10 for k in ARMS}


def settings(n):
    seed,_,size=PLAN[n]
    rng=random.Random(seed*113+989)
    stages=[0,1,2,3]*(3*size//4)
    rng.shuffle(stages)
    shift={94:0,95:2,96:5}[n]
    arms=list(ARMS[shift:]+ARMS[:shift])
    return dict(n=3*size,initial=8,seed=seed,max_tokens=32,length=1024,warm=stages,
                tick_ms=40.,guard_ms=1250,arms=arms,repeats=2)


def clip(r):
    # There is at most one new (zero-depth) leaf. A predicted stop never
    # becomes the input to an executed row. A truncated prefix may not
    # reach the last edge, in which case its existing stop remains valid.
    if r.outputs and r.outputs[-1] in STOP:
        r.path.clear()
    if not r.path:
        r.stop=False
    elif r.path[-1].depth==0:
        r.stop=r.path[-1].token in STOP
        if r.stop:
            assert len(r.path)>1
            r.path.pop()
    elif len(r.outputs)+len(r.path)==r.limit:
        r.stop=False
    assert not r.stop or (r.path and r.path[-1].depth>0)


def advance(engine,requests,counts,stats,clock):
    step(engine,requests,counts,stats,clock=clock)
    for r,k in zip(requests,counts,strict=True):
        if k:
            clip(r)


def admissions(mode,now,active,paths,left,queue,at,cfg):
    # Never sort by a predicted length or peek at a reference.
    return decide("earliest",LIMIT[mode],now,active,paths,left,queue,at,cfg)


class Cache(Base):
    def __init__(self,mode):
        assert mode in ARMS
        super().__init__("pool")
        self.variant=mode
        self.soft={"last":1,"seal":3}.get(mode,0)
        self.claimed=set()
        self.closed=set()

    def plan(self,active,paths,left,counts,done,marked):
        # One continuous spell of speculative retirement per user. A
        # nonterminal replacement ends eligibility as soon as it appears.
        self.closed.update(j for j in self.claimed if j not in marked)
        visible=left.copy()
        if self.variant not in ("blind9","hard"):
            for j in marked:
                visible[j]=len(paths[j])
        if self.variant=="free":
            return super().plan(active,paths,visible,counts,done)
        self.generation+=1
        tick=self.generation
        keep={(j,b) for j in active for b in paths[j][:counts[j]]}
        assert len(keep)<=WIDTH and all(self.loaded[key]<done for key in keep)
        for key in keep:
            self.last[key]=tick
        holes=sorted(set(range(FRAMES))-set(self.owner.values()),reverse=True)
        cold=[]
        loads=[]
        for order,j in enumerate(active):
            p=paths[j]
            k=counts[j]
            horizon=visible[j]
            nxt=predict(p,k,horizon)
            rem=horizon-int(k>0 and p[0]==3)
            for b in range(4):
                key=j,b
                if key in keep:
                    continue
                if dormant(p,horizon,b):
                    soft=horizon<left[j]
                    allow=(not soft or (horizon<=self.soft and j not in self.closed))
                    if LIMIT[self.variant]>9 and allow and key in self.owner and self.loaded[key]<done:
                        cold.append((soft,horizon,-b,order,key))
                    continue
                if key not in self.owner:
                    eta,idx=lookahead(nxt,rem,b)
                    blocked=k==0 and b==p[0]
                    loads.append(((not blocked,idx,eta,order,b),key))
        cold.sort(reverse=True)
        moves=[]
        for _,key in sorted(loads):
            j,b=key
            if holes:
                slot=holes.pop()
            elif cold and self.serial-done<2:
                soft,_,_,_,victim=cold.pop()
                if soft:
                    self.claimed.add(victim[0])
                slot=self.owner.pop(victim)
                self.drops.append([tick,*victim,slot,j,b])
                del self.last[victim],self.loaded[victim]
            else:
                break
            self.repeats+=int(key in self.used)
            self.used.add(key)
            self.owner[key]=slot
            self.loaded[key]=self.serial
            self.last[key]=tick
            self.serial+=1
            moves.append([j,b,slot])
        assert len(set(self.owner.values()))==len(self.owner)<=FRAMES
        assert all(self.loaded[key]<done for key in keep)
        assert keep or self.serial>done
        return moves
