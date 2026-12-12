"""Check LRPT for a single prompt against all legal schedules on small cases."""
from functools import lru_cache
from itertools import combinations, product
import json
from document_stream import positions


def advance(state, k, balanced):
    done=state.count(4)
    take=positions(state,done,min(k,len(state)-done),balanced)
    out=tuple(x+(i in take) for i,x in enumerate(state))
    assert out==tuple(sorted(out,reverse=True)) and max(out)<=4
    return out


def run(n,budget,balance):
    s=(0,)*n
    log=[]
    for k in budget:
        s=advance(s,k,balance)
        log.append([s.count(d) for d in range(5)])
        if s[-1]==4:
            break
    return log


@lru_cache(None)
def legal(state,k):
    # Brute force, including deliberately using less than the available budget.
    choices=[]
    for take in range(min(len(state),k)+1):
        for idx in combinations(range(len(state)),take):
            out=tuple(x+(i in idx) for i,x in enumerate(state))
            if max(out)<=4 and out==tuple(sorted(out,reverse=True)):
                choices.append(out)
    return choices


@lru_cache(None)
def best(state,budgets):
    if not budgets or state[-1]==4:
        return sum(state)
    return max(best(out,budgets[1:]) for out in legal(state,budgets[0]))


def validate():
    tested=gain=0
    for n in range(1,5):
        for budgets in product(range(n+1),repeat=5):
            start=(0,)*n
            high=low=start
            for k in budgets:
                low=advance(low,k,True)
                high=advance(high,k,False)
            assert sum(low)==best(start,budgets)
            tested+=1
            gain+=sum(low)>sum(high)
    fixed=0
    for n in range(1,101):
        for k in range(1,49):
            bound=max(4,(4*n+k-1)//k)
            schedule=run(n,[k]*bound,True)
            assert schedule[-1][-1]==n and len(schedule)==bound
            fixed+=1
    a=run(60,[48]*8,False)
    b=run(60,[48]*8,True)
    assert len(a)==8 and len(b)==5
    return dict(variable_profiles=tested,strictly_more_work=gain,constant_profiles=fixed,
                counts_by_completed_quanta={"wave":a,"balance":b})


if __name__=="__main__":
    print(json.dumps(validate(),indent=2))
