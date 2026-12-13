"""Select by offered demand only. Never inspect model outputs or observed timings."""
from horizon import arrivals
from traffic import profile


def choose():
    found=[]
    for seed in range(131,1000001):
        _,w=profile(seed,24,8,2,"fast")
        if min(w[:8])==24 and w[8]>=20:
            at=arrivals(seed,24,8,1800)
            if at[8]<=150:
                found.append(seed)
                if len(found)==2:
                    return found
    raise ValueError("not enough pressure cases")


if __name__=="__main__":
    print(choose())
