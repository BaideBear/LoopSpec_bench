"""Predict first delivery if no one lends a band. No future arrivals or per-token times."""
import heapq


def first_if_waiting(now,dt,copy,residents,queue,debts=None):
    """residents = [(remaining cap, root depth in 8-loop steps), ...].
    queue = {request: (arrival, remaining cap, depth)} for all waiting streams.
    debts = {request: second-token deadline} among those queued for reentry.
    All owner bands must already be resident.
    """
    assert dt>0 and copy>0 and residents
    free=[now+(left+3-d)*dt for left,d in residents]
    heapq.heapify(free)
    pending=dict(queue)
    debts={} if debts is None else debts
    assert set(debts)<=set(queue)
    assert all(a<=now and left>0 and 0<=d<=3 for a,left,d in pending.values())
    # Earliest estimate if the user were first, with nothing else pending.
    solo={j:free[0]+copy*(132-32*d)/132+(4-d)*dt for j,(_,_,d) in pending.items()}
    first={}
    tx=now
    while pending:
        t=heapq.heappop(free)
        def key(j):
            a,_,d=pending[j]
            if j in debts:
                return -2,debts[j],j
            if t-a>=1250:
                return -1,a,j
            last=a+500-(4-d)*dt
            return (1 if t+copy*(132-32*d)/132<=last else 2),last,j
        j=min(pending,key=key)
        _,left,d=pending.pop(j)
        start=max(t,tx)
        tx=start+copy
        first[j]=start+copy*(132-32*d)/132+(4-d)*dt
        heapq.heappush(free,max(tx,first[j]+(left-1)*dt))
    return solo,first
