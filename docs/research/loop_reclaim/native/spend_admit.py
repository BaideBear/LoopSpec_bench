"""Admission decisions use only arrival time, live depths and remaining work caps."""

def latest_two(p,arrival,dt):
    # One decision to upload before the initial row. Each subsequent
    # row crosses one of four 8-loop bands, up to the exact R32 head.
    first=5-p[0]
    second=5-p[1] if len(p)>1 else 6
    return arrival+min(500-first*dt,600-second*dt)


def decide(rule,limit,now,active,paths,left,queue,at,cfg):
    count=limit-len(active)
    if not count or not queue:
        return []
    dt=cfg["tick_ms"]
    chosen=[]
    unseen=set(queue)
    # The next possible opening at ideal forward progress. Recompute
    # after each admitted request, never using actual future release times.
    horizon=min(((left[j]+3-paths[j][0])*dt for j in active),default=float("inf"))
    while unseen and len(chosen)<count:
        def key(j):
            a=at[j]
            if now-a>=1250:
                return (0,a,j)
            if rule=="arrival":
                return (1,a,j)
            if rule=="short":
                return (1,left[j],a,j)
            if rule=="plain":
                # A fixed startup estimate for every request, no depth access.
                return (1 if now<=a+500-3*dt else 2,left[j],a,j)
            p=paths[j]
            due=latest_two(p,a,dt)
            cost=4*left[j]-sum(p)
            if due<now:
                return (3,cost,a,j)
            if rule=="earliest":
                return (1,due,cost,a,j)
            if rule=="least":
                return (1,cost,due,a,j)
            assert rule=="window"
            # Jobs that cannot wait for a regular opening form one class.
            # Within it, retire the least remaining loop work first.
            return (1 if due<now+horizon else 2,cost,due,a,j)
        j=min(unseen,key=key)
        chosen.append(j)
        unseen.remove(j)
        horizon=min(horizon,(left[j]+3-paths[j][0])*dt)
    return chosen
