"""Schedule whole transactions of admitted Huginn streams. No reference answers."""
from dataclasses import dataclass
from math import inf
from itertools import combinations

POLICIES=("fifo","arrival","flat","root","depth","protect","flat_protect","root_protect",
          "flat_pack","root_pack","depth_pack")
GUARD=1250.


@dataclass(frozen=True)
class Job:
    user:int
    band:int
    slot:int
    size:int

    @property
    def key(self):
        return self.user,self.band

    @property
    def address(self):
        # Private snapshots write the lane, bands write the frame.
        return self.band==-1,self.slot


def order(path):
    assert path and path==sorted(set(path),reverse=True) and 0<=path[-1]<=path[0]<4
    holes=list(range(4))
    seq=[-1]
    for b in path:
        seq.extend(holes[b:])
        holes=holes[:b]
    seq.extend(holes)
    return seq


def targets(path,arrival,tick,mode):
    # A predicted cost for ranking only. Price the graph that consumes
    # the newly ready band too. Keep the same physical order in all arms.
    assert 0<tick<=100.
    if mode=="flat":
        return {b:arrival+500 for b in range(4)}
    assert mode in ("depth","root")
    p=path if mode=="depth" else path[:1]
    first={b:next((i for i,d in enumerate(p) if d<=b),len(p)) for b in range(4)}
    return {b:arrival+500+100*i-(4-b)*tick for b,i in first.items()}


def cutoffs(path,arrival,sizes,rate,tick,mode):
    # The last feasible isolated start at head k is
    # min_{i >= k} (due[i] - sum_{h=k..i} bytes[h]/budget).
    # Scoring charges the full current transaction, including the last.
    assert rate>0 and set(sizes)==set(range(-1,4)) and min(sizes.values())>0
    deadlines=targets(path,arrival,tick,mode)
    bound=inf
    result={}
    for b in reversed(order(path)):
        bound=min(bound,deadlines.get(b,inf))-sizes[b]/(rate*1e6)
        result[b]=bound
    return result


class Dispatch:
    """One outstanding head per admitted user and per destination.

    accept() order is the same as the producer's. The worker decides
    after the previous issue's budget has elapsed, without lookahead.
    """
    def __init__(self,policy,rate=20,tick=40.):
        assert policy in POLICIES and rate>0
        self.policy=policy
        self.rate=rate
        self.tick=tick
        self.users={}
        self.queue=[]
        self.seen={}
        self.due={}
        self.cost={}
        self.emitted=0

    def admit(self,j,path,arrival,sizes):
        assert j not in self.users
        self.users[j]=(arrival,order(path))
        self.seen[j]=0
        mode={"fifo":"depth","arrival":"depth","protect":"depth"}.get(
            self.policy,self.policy.removesuffix("_protect").removesuffix("_pack"))
        self.due[j]=cutoffs(path,arrival,sizes,self.rate,self.tick,mode)
        self.cost[j]=sizes.copy()

    def accept(self,job):
        j,b=job.key
        assert job.size==self.cost[j][b] and self.users[j][1][self.seen[j]]==b
        self.seen[j]+=1
        self.queue.append(job)

    def pack(self,heads,now):
        # All suffix lengths are available from each admitted host snapshot.
        # Each job's tightened finish time is its isolated latest start
        # plus its own charge. EDD then respects each user's precedence.
        users=sorted(heads,key=lambda j:(self.users[j][0],j))
        work=[]
        for j in users:
            seq=self.users[j][1]
            for b in seq[seq.index(heads[j]):]:
                duration=self.cost[j][b]/(self.rate*1e6)
                work.append((self.due[j][b]+duration,j,b,duration))
        work.sort()
        # The actual cache has nine admission slots. If many retired
        # users still own outstanding writes, do not enumerate them.
        if len(users)>9:
            return None
        for n in range(len(users),0,-1):
            for chosen in combinations(users,n):
                end=now
                first=None
                for deadline,j,b,cost in work:
                    if j not in chosen:
                        continue
                    if first is None:
                        first=j
                    end+=cost
                    if end>deadline+1e-7:
                        break
                else:
                    return first
        return None

    def pop(self,now):
        assert self.queue
        # Preserve order on both kinds of resource even for jobs whose
        # request has already reached EOS before a later band gets copied.
        owners=set()
        addresses=set()
        scores=[]
        for i,item in enumerate(self.queue):
            j,b=item.key
            eligible=j not in owners and item.address not in addresses
            owners.add(j)
            addresses.add(item.address)
            if not eligible:
                continue
            a=self.users[j][0]
            assert a<=now+1e-5
            deadline=self.due[j][b]
            if self.policy=="fifo":
                key=(0,i)
            elif now-a>=GUARD:
                key=(0,a,i)
            elif self.policy=="arrival":
                key=(1,a,i)
            else:
                skip=self.policy.endswith("protect") and now>deadline
                key=(2 if skip else 1,deadline,a,i)
            scores.append((key,i))
        key,k=min(scores)
        if self.policy.endswith("_pack") and key[0]!=0 and len(scores)>1:
            idx={self.queue[i].user:i for _,i in scores}
            winner=self.pack({j:self.queue[i].band for j,i in idx.items()},now)
            if winner is not None:
                k=idx[winner]
        self.emitted+=1
        return self.queue.pop(k),k
