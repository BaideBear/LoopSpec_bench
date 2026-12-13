"""Causal tail retirement and prefix-width allocation on the frozen 36-frame layout."""
from pool_policy import Cache as Base, WIDTH, FRAMES, predict, lookahead
from pool_policy import admissions as select

ARMS=("rank9","pool","finish","lease","both","guard","guard_lru","guard_both")
LIMIT={k:9 if k=="rank9" else 10 for k in ARMS}


def admissions(mode,*args):
    assert mode in ARMS
    gate="guard" if mode.startswith("guard") else ("rank9" if mode=="rank9" else "pool")
    return select(gate,*args)


def dormant(p,remaining,b):
    # No new input can be appended before a rejection. All surviving
    # positions only advance to larger bands. This includes a partially
    # advanced prefix and does not require an acceptance forecast.
    return len(p)==remaining and b<p[-1]


class Cache(Base):
    def __init__(self,mode):
        assert mode in ARMS
        super().__init__("lru" if mode=="guard_lru" else mode if mode in ("rank9","guard") else "pool")
        self.arm=mode
        self.drain=mode in ("finish","both","guard_both")
        self.loan=mode in ("lease","both","guard_both")

    def allocate(self,active,paths,masks,left):
        if not self.drain:
            return super().allocate(active,paths,masks)
        # Everyone with a ready root gets one row. At saturation, use
        # extra rows to empty a suffix and release its shallow bands.
        cap={j:next((i for i,d in enumerate(paths[j]) if not masks[j]>>d&1),len(paths[j]))
             for j in active}
        if sum(cap.values())<=WIDTH:
            return cap
        n=len(active)
        shift=self.generation%n
        order=active[shift:]+active[:shift]
        order.sort(key=lambda j:(left[j]>len(paths[j]),left[j]+3-paths[j][0]))
        take={j:int(cap[j]>0) for j in active}
        rest=WIDTH-sum(take.values())
        for j in order:
            k=min(rest,cap[j]-take[j])
            take[j]+=k
            rest-=k
        assert not rest
        return take

    def plan(self,active,paths,left,counts,done):
        if not self.loan:
            return super().plan(active,paths,left,counts,done)
        self.generation+=1
        step=self.generation
        keep={(j,b) for j in active for b in paths[j][:counts[j]]}
        assert len(keep)<=WIDTH and all(self.loaded[key]<done for key in keep)
        for key in keep:
            self.last[key]=step
        holes=sorted(set(range(FRAMES))-set(self.owner.values()),reverse=True)
        victims=[]
        todo=[]
        for order,j in enumerate(active):
            p,k=paths[j],counts[j]
            nxt=predict(p,k,left[j])
            rem=left[j]-int(k>0 and p[0]==3)
            for b in range(4):
                key=j,b
                if dormant(p,left[j],b):
                    if key in self.owner and self.loaded[key]<done:
                        assert key not in keep
                        # A mismatch starts at zero. Prefer loaning a
                        # deeper dormant band so it has time to return.
                        victims.append((left[j],-b,order,key))
                elif key not in self.owner:
                    need=not k and b==p[0]
                    eta,pos=lookahead(nxt,rem,b)
                    # A new root after a correction gets priority over
                    # discretionary prefetch. Never read a missing frame.
                    todo.append((not need,eta,pos,order,b,key))
        victims.sort(reverse=True)
        moves=[]
        for *_,key in sorted(todo):
            j,b=key
            if holes:
                slot=holes.pop()
            elif victims and self.serial-done<2:
                old=victims.pop()[-1]
                slot=self.owner.pop(old)
                self.drops.append([step,*old,slot,j,b])
                del self.loaded[old],self.last[old]
            else:
                break
            self.repeats+=int(key in self.used)
            self.used.add(key)
            self.owner[key]=slot
            self.loaded[key]=self.serial
            self.last[key]=step
            self.serial+=1
            moves.append([j,b,slot])
        assert len(set(self.owner.values()))==len(self.owner)<=FRAMES
        assert all(self.loaded[key]<done for key in keep)
        # At most four user-band pairs are missing with ten live users.
        # If no copy is pending, at least one complete lane can progress.
        assert keep or self.serial>done
        return moves
