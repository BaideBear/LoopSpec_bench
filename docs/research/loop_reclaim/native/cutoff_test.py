"""n33 CPU checks for the isolated priced-chain surrogate, not measured service."""
from itertools import combinations
from random import Random
import json
from cutoff_policy import Dispatch,Job,GUARD,POLICIES,order,cutoffs,targets
from frontier import need
from gate_envelope import latest


def interleave(paths,now,dues,charges):
    # Exhaustively find all users that may start a feasible nonpreemptive
    # interleaving. No use of tightened dates in this independent solver.
    if not any(paths.values()):
        return {None}
    first=set()
    for j,path in paths.items():
        if not path:
            continue
        b=path[0]
        end=now+charges[j][b]/20e6
        if b!=-1 and end>dues[j][b]+1e-7:
            continue
        if interleave(paths|{j:path[1:]},end,dues,charges):
            first.add(j)
    return first


def test():
    pset=[list(v) for n in range(1,5) for v in combinations(range(3,-1,-1),n)]
    rng=Random(20261213)
    exact=orders=solved=0
    for p in pset:
        seq=order(p)
        assert seq==[-1]+sum(need(p),[])
        for dt in (25,50,100):
            # If a graph ends at k*dt, its ready cutoff is (k-1)*dt.
            due=targets(p,0,dt,"depth")
            lim=latest(p,[(500+100*i)//dt for i in range(8)])
            assert due=={b:(v-1)*dt for b,v in lim.items()}
            for _ in range(20):
                costs={b:rng.randint(1,700)*10**6 for b in seq}
                calc=cutoffs(p,0,costs,20,dt,"depth")
                for h,b in enumerate(seq):
                    rhs=min(due[seq[l]]-sum(costs[f] for f in seq[h:l+1])/20e6
                            for l in range(max(h,1),5))
                    assert abs(calc[b]-rhs)<1e-7
                    exact+=1
    for _ in range(600):
        count=rng.randint(1,3)
        users=list(range(count))
        mode=rng.choice(["depth","root","flat"])
        active=Dispatch(mode+"_pack")
        now=rng.uniform(330,610)
        paths={}
        ds={}
        for j in users:
            p=rng.choice(pset)
            arrival=rng.randrange(120)
            seq=order(p)
            k=rng.randint(2 if count==3 else 0,4)
            paths[j]=seq[k:]
            active.admit(j,p,arrival,{b:rng.randint(1,700)*10**6 for b in seq})
            ds[j]=targets(p,arrival,40.,mode)
        ans=active.pack({j:seq[0] for j,seq in paths.items()},now)
        possible=set()
        for n in range(count,0,-1):
            for sub in combinations(sorted(users,key=lambda j:(active.users[j][0],j)),n):
                possible=interleave({j:paths[j] for j in sub},now,ds,active.cost)
                if possible:
                    break
            if possible:
                break
        assert ans in possible if possible else ans is None
        solved+=bool(possible)
    for policy in POLICIES:
        for _ in range(40):
            q=Dispatch(policy)
            jobs=[]
            for j in range(5):
                p=rng.choice(pset)
                sizes={b:rng.randint(1,700)*10**6 for b in order(p)}
                q.admit(j,p,j*30,sizes)
                for b in order(p):
                    x=Job(j,b,rng.randrange(6),sizes[b])
                    q.accept(x)
                    jobs.append(x)
            replay=[]
            now=200
            while q.queue:
                job,idx=q.pop(now)
                replay.append(job)
                now+=job.size/20e6
            assert set(replay)==set(jobs)
            for key in (lambda z:z.user,lambda z:z.address):
                for v in set(map(key,jobs)):
                    assert [x for x in replay if key(x)==v]==[x for x in jobs if key(x)==v]
            orders+=1
        # An eligible aged transfer takes precedence over a fresher user.
        q=Dispatch(policy)
        for j in (0,1):
            q.admit(j,[0],j*1000,dict.fromkeys(range(-1,4),10**6))
            q.accept(Job(j,-1,j,10**6))
        assert q.pop(GUARD)[0].user==0
    return dict(prices=exact,enumerated_cases=600,feasible_cases=solved,drain_orders=orders)


if __name__=="__main__":
    print(json.dumps(test(),indent=2))
