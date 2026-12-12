"""A time-limited first delivery that anticipates a later full admission.

No CUDA calls, no future arrivals and no answer lengths. Remaining work is
the advertised generation cap. A correction may invalidate a release forecast.
"""

from admission_forecast import first_if_waiting

NEED=("need","needfull","solo","needone")
FULL=("wholecost","needfull")
PRIORITY=("pledge","immediate","wholecost")+NEED
MODES=("order","eager","reserve","fifo","blind","reservefifo")+PRIORITY


def priority(j,rs,arrivals,now,dt,copy,guard):
    r=rs[j]
    d=r.depths()[0]
    remaining=(4-d)*dt
    if r.sent:
        assert len(r.sent)==1
        due=r.sent[0]+750
    else:
        due=arrivals[j]+500
    if guard=="reservefifo":
        return arrivals[j],j
    if guard=="fifo":
        return due,arrivals[j],j
    # Give pending second deliveries the same order as in the
    # forecast. Stop making new commitments if anyone is over age.
    if guard in PRIORITY and r.sent:
        return -2,due,j
    # If an expired stream waits too long, restore its original priority.
    # Priority among ordinary jobs applies to the non-loan control too.
    if now-arrivals[j]>=1250:
        return -1,arrivals[j],j
    if r.sent:
        return 0,due-remaining,j
    can_start=now+copy*(132-32*d)/132+remaining<=due
    return (1 if can_start else 2),due-remaining,j


def forecast(rs,owners,donor,pending,now,dt,copy,whole=False):
    # Protect all earlier pending second deliveries. A full copy serializes
    # with previous copies, while computation can proceed independently.
    frees=[]
    for i,j in enumerate(owners):
        r=rs[j]
        left=r.limit-len(r.outputs)
        frees.append((left+3-r.depths()[0])*dt+(2*dt+(2 if whole else 1)*copy if donor==i else 0))
    frees.sort()
    demands=[]
    for j in pending:
        d=rs[j].depths()[0]
        demands.append((rs[j].sent[0]+750-now,(4-d)*dt))
    # Conservatively budget R0 in case the current successor is rejected.
    demands.append((750,4*dt))
    if len(demands)>len(frees):
        return False
    # A partial load and return consume the last band twice.
    cursor=2*copy if whole else 2*copy*36/132
    for free,(due,compute) in zip(frees,sorted(demands)):
        cursor=max(cursor,free)+copy
        if cursor+compute>due:
            return False
    return True


def dispatch(cfg,guard,rs,arrivals,owners,entry,masks,now,held,q):
    dt,copy=cfg["tick_ms"],cfg["copy_ms"]
    live=set(owners)|set(held.values())
    queued=[j for j,a in enumerate(arrivals) if a<=now and j not in live and rs[j].path]
    if not queued:
        return []
    empty=[i for i,j in enumerate(owners) if masks[i]==15 and (j<0 or not rs[j].path)]
    if empty:
        queued.sort(key=lambda j:priority(j,rs,arrivals,now,dt,copy,guard))
        return list(zip(empty,queued))
    # While the long histories are full, only allow a short loan.
    # Always return to the original owner. Never evict a running stream in full.
    if guard=="order" or held or any(m!=15 for m in masks):
        return []
    if guard in PRIORITY and any(now-arrivals[j]>=1250 for j in queued):
        return []
    eligible=[j for j in queued if not rs[j].sent and j>=cfg["initial"] and
              rs[j].depths()[0]==3 and now+copy*36/132+dt<=arrivals[j]+500]
    if not eligible:
        return []
    donors=[]
    for i,j in enumerate(owners):
        r=rs[j]
        left=r.limit-len(r.outputs)
        if (j>=cfg["hot"] and len(r.sent)-entry[i]>=q and left>2 and
                now+4*dt+2*copy<=r.sent[-1]+750):
            donors.append((left,r.sent[-1],-i))
    if not donors:
        return []
    i=-max(donors)[2]
    pending=[j for j in queued if rs[j].sent]
    if guard in NEED:
        if guard=="needone" and pending:
            return []
        # Estimate which requests are lost if no additional visit is
        # issued. Earlier commitments always have priority for reentry.
        live_work=[(rs[j].limit-len(rs[j].outputs),rs[j].depths()[0]) for j in owners]
        qinfo={j:(arrivals[j],rs[j].limit-len(rs[j].outputs),rs[j].depths()[0]) for j in queued}
        debt={j:rs[j].sent[0]+750 for j in pending}
        solo,ordered=first_if_waiting(now,dt,copy,live_work,qinfo,debt)
        expected=solo if guard=="solo" else ordered
        eligible=[j for j in eligible if expected[j]>arrivals[j]+500]
        if not eligible:
            return []
    b=min(eligible,key=lambda j:(arrivals[j],j))
    if guard=="blind":
        if pending:
            return []
    elif guard in ("reserve","reservefifo","fifo","pledge","wholecost")+NEED:
        if not forecast(rs,owners,i,pending,now,dt,copy,guard in FULL):
            return []
    return [(i,b)]
