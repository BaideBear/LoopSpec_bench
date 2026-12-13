"""Cross-check the opportunity count using a recursive stage/skip enumeration."""
from functools import lru_cache
from itertools import combinations,product
from chain_capacity import run


def optimum(steps,p,method,lag):
    @lru_cache(None)
    def search(t,path,sent,delay):
        if t==len(steps) or not path:
            return sent
        if delay:
            return search(t+1,path,sent,0)
        best=search(t+1,path,sent,0)
        width=1 if method=="serial" or (method=="first" and sent==0) else len(path)
        d=min(path[:width])
        ids=[i for i in range(width) if path[i]==d]
        if len(ids)<=steps[t]:
            if d==3:
                value=search(t+1,path[width:],sent+width,lag)
            else:
                nxt=tuple(x+(i in ids) for i,x in enumerate(path))
                value=search(t+1,nxt,sent,lag)
            best=max(best,value)
        return best
    return search(0,p,0,lag)


if __name__=="__main__":
    n=0
    for path in combinations(range(4),3):
        p=path[::-1]
        for method,lag in product(("serial","first","sweep"),(0,1)):
            for width in product(range(4),repeat=5):
                steps=width+(3,)*5
                assert run(steps,p,method,lag)==optimum(steps,p,method,lag)
                n+=1
            for size in range(20):
                steps=[3]*size
                assert run(steps,p,method,lag)==optimum(steps,p,method,lag)
                n+=1
    print("Capacity checks",n)
