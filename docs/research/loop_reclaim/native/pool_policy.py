"""A fixed 36-band cache. Decisions see arrived users and their current paths only."""
from booking import schedule

ARMS=("eight","nine","roll","twins","lru","pool","guard","rank9")
LIMIT=dict(eight=8,nine=9,roll=9,twins=10,lru=10,pool=10,guard=10,rank9=9)
LANES=10
FRAMES=36
WIDTH=32


def frame(slot):
    assert 0<=slot<FRAMES
    return 132*(slot//4)+2+32*(slot%4)


def ends(lane):
    assert 0<=lane<LANES
    return (132*lane,132*lane+130) if lane<9 else (1188,1190)


def path_order(p):
    return sorted(range(4),key=lambda b:next((u for u,d in enumerate(p) if d<=b),len(p)))


def predict(p,k,left):
    # The real update discards the mismatching suffix. Plan for survival
    # only, and always recheck actual dependencies before execution.
    assert p==sorted(set(p),reverse=True) and p and left>=len(p) and 0<=k<=len(p)
    ds=[x+int(i<k) for i,x in enumerate(p)]
    if k==len(p) and len(p)<left:
        ds.append(0)
    return [d for d in ds if d<4]


def lookahead(p,left,b):
    # If no new input can be launched, shallow bands are only needed on
    # rejection. Otherwise the next new input may start at zero next step.
    if not p:
        return (10,10)
    choices=[(b-x,i) for i,x in enumerate(p) if x<=b]
    choices.append((b+1 if left>len(p) else 6+b,4))
    return min(choices)


def admissions(mode,now,active,paths,left,queue,arrivals,cfg):
    spare=LIMIT[mode]-len(active)
    if spare<=0 or not queue:
        return []
    resident=[(left[j],paths[j][0]) for j in active]+[(0,0)]*spare
    q={j:(arrivals[j],paths[j],[]) for j in queue}
    order,_=schedule(now,resident,q,cfg,"slots",False)
    selected=order[:spare]
    if mode=="guard" and selected and len(active)+len(selected)==10:
        # Loan a tenth lane only when it can plausibly save a first
        # deadline and the next regular opening would put that at risk.
        j=selected[-1]
        dt=cfg["tick_ms"]
        d=paths[j][0]
        target=arrivals[j]+500-now
        cost=(4-d)*dt+cfg["copy_ms"]*(132-32*d)/132
        opening=min((left[i]+3-paths[i][0])*dt for i in active+selected[:-1])
        if not cost<=target<=cost+opening+dt:
            selected.pop()
    return selected


class Cache:
    """Frame ownership changes at readout boundaries. All DMA is in order."""
    def __init__(self,mode):
        assert mode in ARMS
        self.mode=mode
        self.owner={(i,d):4*i+d for i in range(8) for d in range(4)}
        self.last={key:0 for key in self.owner}
        self.loaded={key:-1 for key in self.owner}
        self.serial=0
        self.used=set(self.owner)
        self.drops=[]
        self.repeats=0
        self.generation=0

    def retire(self,j):
        for b in range(4):
            key=(j,b)
            if key in self.owner:
                del self.owner[key]
                del self.loaded[key]
                del self.last[key]

    def ready(self,active,done):
        return {j:sum(1<<d for d in range(4) if self.loaded.get((j,d),10**9)<done) for j in active}

    def allocate(self,active,paths,masks,atomic=False):
        # Preserve causal prefixes. Rotate among equals at the row boundary.
        avail={}
        for j in active:
            p=paths[j]
            k=next((i for i,d in enumerate(p) if not masks[j]>>d&1),len(p))
            avail[j]=0 if atomic and k<len(p) else k
        n=len(active)
        start=self.generation%max(1,n)
        order=active[start:]+active[:start]
        counts={j:0 for j in active}
        spare=WIDTH
        if atomic:
            for j in order:
                if spare>=avail[j]:
                    counts[j]=avail[j]
                    spare-=avail[j]
            return counts
        for level in range(4):
            for j in order:
                if spare and avail[j]>level:
                    counts[j]+=1
                    spare-=1
        return counts

    def plan(self,active,paths,left,counts,done):
        self.generation+=1
        stamp=self.generation
        mode=self.mode
        keep={(j,b) for j in active for b in paths[j][:counts[j]]}
        assert len(keep)<=WIDTH and all(self.loaded[key]<done for key in keep)
        for key in keep:
            self.last[key]=stamp
        rank={}
        immediate=set()
        for i,j in enumerate(active):
            p,k=paths[j],counts[j]
            if not k:
                immediate.add((j,p[0]))
            projected=predict(p,k,left[j])
            remains=left[j]-int(k>0 and p[0]==3)
            for b in range(4):
                eta,pos=lookahead(projected,remains,b)
                rank[j,b]=(eta,pos,i,b)
        fixed=mode in ("eight","nine","roll","twins")
        if fixed:
            # The first eight lanes are always full. The split comparator
            # rotates two frames per guest, including when only one waits.
            desired=set()
            for i,j in enumerate(active):
                keys=[(j,b) for b in range(4)]
                if mode=="twins" and i>=8:
                    desired.update(sorted(keys,key=lambda k:(k not in keep,rank[k]))[:2])
                elif mode=="roll" and i>=8:
                    desired.update(k for k in keys if k in self.owner or rank[k][0]==0)
                else:
                    desired.update(keys)
            assert keep<=desired and len(desired)<=FRAMES
        else:
            # Active graph reads cannot be displaced. Among the other
            # frames, prefer a near recurrence or a current root miss.
            ordered=sorted(rank,key=lambda k:(k not in keep,k not in immediate,
                                               rank[k][:2],k not in self.owner,rank[k][2:]))
            desired=set(ordered[:FRAMES])
        if mode=="lru":
            # Demand misses only when full. Avoid speculative LRU thrashing.
            # Empty frames can still serve the initial prefetch.
            candidates=[k for k in self.owner if k not in keep and k not in immediate
                        and self.loaded[k]<done]
            candidates.sort(key=lambda k:(self.last[k],k))
        else:
            candidates=[k for k in self.owner if k not in desired and self.loaded[k]<done]
            candidates.sort(key=lambda k:rank[k],reverse=True)
        holes=sorted(set(range(FRAMES))-set(self.owner.values()),reverse=True)
        moves=[]
        pending=sorted(desired-self.owner.keys(),key=lambda k:(k not in immediate,rank[k]))
        if mode in ("eight","nine"):
            pending=sorted(pending,key=lambda k:(active.index(k[0]),path_order(paths[k[0]]).index(k[1])))
        for key in pending:
            j,b=key
            if not fixed and not holes and self.serial-done>=2:
                break
            if mode=="lru" and not holes and b not in paths[j]:
                continue
            if mode=="twins" and active.index(j)>=8 and sum(u==j for u,d in self.owner)>=2:
                local=next((c for c in candidates if c[0]==j),None)
                if local is None:
                    continue
                candidates.remove(local)
                old=local
            elif holes:
                old=None
            elif candidates:
                old=candidates.pop(0)
            else:
                break
            if old is None:
                slot=holes.pop()
            else:
                slot=self.owner.pop(old)
                self.drops.append([stamp,*old,slot,j,b])
                del self.last[old],self.loaded[old]
            if key in self.used:
                self.repeats+=1
            self.used.add(key)
            self.last[key]=stamp
            self.owner[key]=slot
            self.loaded[key]=self.serial
            moves.append([j,b,slot])
            self.serial+=1
        assert len(set(self.owner.values()))==len(self.owner)<=FRAMES
        assert all(self.loaded[k]<done for k in keep)
        return moves
