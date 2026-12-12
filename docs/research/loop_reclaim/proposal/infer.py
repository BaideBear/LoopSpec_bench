"""Recover a feasible grouping of the flattened Huginn lane trace. Not a timing replay."""
import subprocess, re,json
from pathlib import Path
from collections import Counter
from functools import lru_cache
SRC='96e27701:docs/research/global_speculation_forest/experiments/20261210-loopmax-reproduction/evidence/'
def read(name):
    return subprocess.check_output(['git','show',SRC+name],text=True)
A=[tuple(map(int,r.split())) for r in read('joint-b64.txt').splitlines()]
log=read('serve-joint-b64.log')
births=[]; done=[]; history=[]
for line in log.splitlines():
    if 'Prefill batch,' in line:
        births.append(tuple(map(int,re.search(r'new-seq: (\d+), #new-token: (\d+).*running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+)',line).groups())))
        history.append(len(done))
    elif 'loopmax_generation_metrics {' in line:
        done.append(json.loads(line.split("loopmax_generation_metrics ")[1]))
assert [e['output_tokens'] for e in done]==[8]+[512]*65
assert len(A)==sum(r['verification_rounds'] for r in done)
for r in done[:2]:
    nr=r['verification_rounds']
    assert sum(v for m,v in A[:nr])==r['output_tokens']-1
    A=A[nr:]
births=births[2:]; done=done[2:]; history=[x-2 for x in history[2:]]
assert len(A)==3155 and sum(v for m,v in A)==64*511
assert sum(x[0] for x in births)==64 and sum(x[1] for x in births)==20476
def one(pos,live,d):
    if not live or pos+len(live)>len(A): return
    nxt=[];end=[]
    for (rid,n,g,p),(m,y) in zip(live,A[pos:pos+len(live)]):
        n+=1
        p+=min(16,511-g)-1
        g+=y
        if g>511: return
        if g==511: end.append((n,p))
        else: nxt.append((rid,n,g,p))
    if end:
        expect=[(r['verification_rounds'],r['proposed_tokens']) for r in done[d:d+len(end)]]
        if sorted(end)!=sorted(expect): return
    return pos+len(live),tuple(nxt),d+len(end)

def recover(bound=2):
    # Preserve relative order of survivors. Append new lanes in each prefill group.
    # Explore all permitted delays between a completion and the next refill.
    stats=Counter()
    @lru_cache(None)
    def walk(b,pos,live,d):
        stats[b]+=1
        if b==len(births):
            while live:
                st=one(pos,live,d)
                if st is None: return ()
                pos,live,d=st
            return ((),) if d==64 and pos==len(A) else ()
        while d<history[b]:
            st=one(pos,live,d)
            if st is None: return ()
            pos,live,d=st
        if d!=history[b] or len(live)!=births[b][2]:return ()
        count=births[b][0]
        added=tuple((d+len(live)+k,0,0,0) for k in range(count))
        ret=[]
        for lag in range(bound+1):
            ret.extend(((pos,)+s) for s in walk(b+1,pos,live+added,d))
            if lag==bound:break
            st=one(pos,live,d)
            if st is None:break
            if st[2]!=d:
                ret.extend(((st[0],)+s) for s in walk(b+1,st[0],st[1]+added,st[2]))
                break
            pos,live,d=st
        return tuple(ret)
    sols=walk(0,0,(),0)
    return sols,stats
def replay(bound=80):
    sols,_=recover(bound)
    assert len(sols)==1
    positions=sols[0]
    live=()
    pos=d=b=0
    rounds=[]
    deadlines=[]
    while pos<len(A):
        while b<len(positions) and positions[b]==pos:
            count=births[b][0]
            deadlines.append(len(rounds))
            live+=tuple((d+len(live)+k,0,0,0) for k in range(count))
            b+=1
        row=[(i,511-g,m,y) for (i,n,g,p),(m,y) in zip(live,A[pos:pos+len(live)])]
        rounds.append(row)
        pos,live,d=one(pos,live,d)
    assert b==len(births) and d==64 and len(live)==0
    for i in range(1,len(births)):
        assert births[i][4] == sum(k[1] for k in births[i+1:])
        assert births[i][3] == sum(k[0] for k in births[i+1:])
    assert all(e['accepted_tokens']+e['verification_rounds']==511 for e in done)
    assert len({e['rid'] for e in done})==64
    assert all(0<=m<=15 and 1<=v<=min(rem,16) for group in rounds for rid,rem,m,v in group)
    return rounds,deadlines

if __name__=='__main__':
    for k in [1,2,4,8,80]:
        sols,stats=recover(k)
        print('lag',k,'solutions',len(sols),'nodes',sum(stats.values()))
    print('rounds',len(replay()[0]))
