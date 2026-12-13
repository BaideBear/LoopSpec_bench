"""Bounded exceptions to retirement, tied to the next two output positions."""
from pool_policy import FRAMES,WIDTH,predict,lookahead,admissions as old
from lease_policy import Cache as Parent,dormant
from spend_admit import decide

ARMS=("rank9","pool","short9","phase9","strict","lru20","spend","old20","plain20")
LIMIT={a:9 if a in ("rank9","short9","phase9") else 10 for a in ARMS}
PAID={"spend","lru20","old20","plain20"}
BATCH={91:(148,0),92:(149,3),93:(150,6)}


def admissions(mode,now,active,paths,left,queue,at,cfg):
    if mode in ("rank9","pool","old20"):
        return old("rank9" if mode=="rank9" else "pool",now,active,paths,left,queue,at,cfg)
    rule={"short9":"short","plain20":"plain"}.get(mode,"earliest")
    return decide(rule,LIMIT[mode],now,active,paths,left,queue,at,cfg)


class Cache(Parent):
    def __init__(self,arm):
        assert arm in ARMS
        super().__init__("rank9" if arm=="rank9" else "pool")
        self.arm=arm
        self.loan=arm=="strict"
        self.start={}
        self.charged=set()

    def plan(self,active,paths,left,counts,done):
        if self.arm in ("rank9","pool"):
            return super().plan(active,paths,left,counts,done)
        self.generation+=1
        tick=self.generation
        keep={(j,b) for j in active for b in paths[j][:counts[j]]}
        assert len(keep)<=WIDTH and all(self.loaded[key]<done for key in keep)
        for key in keep:
            self.last[key]=tick
        holes=sorted(set(range(FRAMES))-set(self.owner.values()),reverse=True)
        cold=[]
        eligible=[]
        loads=[]
        for order,j in enumerate(active):
            self.start.setdefault(j,left[j])
            p=paths[j]
            k=counts[j]
            nxt=predict(p,k,left[j])
            rem=left[j]-int(k>0 and p[0]==3)
            # This count is independent of whether the forecast successors
            # survive. A final root always emits exactly one item.
            emitted=self.start[j]-rem
            for b in range(4):
                key=j,b
                if key in keep:
                    continue
                if dormant(p,left[j],b):
                    if key in self.owner and self.loaded[key]<done:
                        cold.append((left[j],-b,order,key))
                    continue
                eta,idx=lookahead(nxt,rem,b)
                if key in self.owner:
                    # A live victim cannot be in a DMA or ready to be
                    # read next step. It can pay for an exception once.
                    if self.loaded[key]<done and j not in self.charged and eta>=1:
                        age=self.last[key]
                        priority=(age,order,b) if self.arm=="lru20" else (-eta,-idx,age,order,b)
                        eligible.append((priority,key))
                    continue
                # Only the next read of a first or second position can
                # trigger a paid eviction. Repairs and later tokens can
                # always claim empty frames or retired history.
                ask=eta==0 and emitted+idx<2
                blocked=(k==0 and b==p[0])
                loads.append(((not blocked,idx,eta,order,b),key,ask))
        credits=max(0,(len(self.start)-8)//2) if self.arm in PAID else 0
        cold.sort(reverse=True)
        eligible.sort(reverse=True)
        moves=[]
        for _,key,ask in sorted(loads):
            j,b=key
            if holes:
                slot=holes.pop()
            else:
                if self.serial-done>=2:
                    break
                if cold:
                    victim=cold.pop()[-1]
                elif ask and len(self.charged)<credits:
                    while eligible and eligible[-1][-1][0] in self.charged:
                        eligible.pop()
                    if not eligible:
                        break
                    victim=eligible.pop()[-1]
                    self.charged.add(victim[0])
                else:
                    continue
                slot=self.owner.pop(victim)
                self.drops.append([tick,*victim,slot,j,b])
                del self.last[victim],self.loaded[victim]
            self.repeats+=int(key in self.used)
            self.used.add(key)
            self.owner[key]=slot
            self.loaded[key]=self.serial
            self.last[key]=tick
            self.serial+=1
            moves.append([j,b,slot])
        assert len(self.charged)<=credits
        assert len(set(self.owner.values()))==len(self.owner)<=FRAMES
        assert all(self.loaded[key]<done for key in keep)
        assert keep or self.serial>done
        return moves
