"""Alternate upload ordering on the same certified donor set."""
from lease_policy import Cache as Lease,dormant,admissions as original
from pool_policy import FRAMES,WIDTH,predict

ARMS=("rank9","finish9","both","cover","cover9","pool")
LIMIT={k:9 if k in ("rank9","finish9","cover9") else 10 for k in ARMS}


def admissions(mode,*args):
    assert mode in ARMS
    return original("rank9" if LIMIT[mode]==9 else "pool",*args)


def order(j,path,owner,position):
    # A descending path partitions the depth axis. Each band is charged
    # to the first surviving token that will have to cross it. At equal
    # token ordinal, finish the shortest incomplete set before splitting.
    out=[]
    top=4
    for i,d in enumerate([*path,0]):
        needed=[b for b in range(d,top) if (j,b) not in owner]
        for b in needed:
            out.append((i,len(needed),position,b,(j,b)))
        top=d
    return out


class Cache(Lease):
    def __init__(self,mode):
        assert mode in ARMS
        self.cover=mode in ("cover","cover9")
        super().__init__("both" if self.cover else "finish" if mode=="finish9" else mode)

    def plan(self,active,paths,left,counts,done):
        if not self.cover:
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
        for pos,j in enumerate(active):
            p,k=paths[j],counts[j]
            nxt=predict(p,k,left[j])
            todo.extend(x for x in order(j,nxt,self.owner,pos) if not dormant(p,left[j],x[3]))
            for b in range(4):
                key=j,b
                if dormant(p,left[j],b):
                    if key in self.owner and self.loaded[key]<done:
                        assert key not in keep
                        # A mismatch starts at zero. Prefer loaning a
                        # deeper dormant band so it has time to return.
                        victims.append((left[j],-b,pos,key))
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
