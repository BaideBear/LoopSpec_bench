"""Independent slot ownership, byte and service audits on n33 CPU."""
from collections import Counter,defaultdict
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean
import json
import sys


def p95(xs):
    return sorted(xs)[ceil(.95*len(xs))-1]


def compact(mode,path):
    if not path:
        return []
    if mode=="restart":
        return [0]
    k={"ids":0,"root_ids":1,"pair_ids":2,"chain":4}[mode]
    return path[:k]+[0]*len(path[k:])


def payload(count,path):
    return 21120*(132*count+sum(3+32*d for d in path if d)) if path else 0


def check_plan(policy,changes,plan):
    # Independent priority definition: which leftmost position first
    # needs this band? For ties, smaller loop indices run first.
    baseline={"page":[0,1,2,3],"layer":[0,1,2,3],"descending":[3,2,1,0],
              "head2":[3,2,0,1]}
    if policy not in (*baseline,"path","rotate"):
        return
    expected=[]
    for i,*_,path in changes:
        if policy=="path":
            def rank(band):
                return next((k for k,d in enumerate(path) if d<=band),len(path))
            order=sorted(range(4),key=rank)
        elif policy=="rotate":
            order=[(path[0]+d)%4 for d in range(4)]
        else:
            order=baseline[policy]
        expected.extend([i,d] for d in order)
    assert expected==plan


def audit_run(d,row):
    n,m,q,c=d["n"],d["m"],d["quantum"],d["rounds"]
    mode=row["snapshot"]
    opening=row.get("opening","eager")
    assert opening in ("eager","one","wave","paced","finish")
    finish=opening=="finish"
    if finish:
        assert d["backed"] and c==1
    last=1 if finish else 2*c
    suffix="/"+opening if opening!="eager" else ""
    donation=row.get("donate","")
    if donation:
        suffix+="/"+donation
        assert mode=="chain" and opening=="paced" and row["policy"] in ("head2","descending")
    assert row["arm"]==mode+"/"+row["policy"]+("/group" if row["barrier"] else suffix)
    assert row["match"] and (row["rep"] or row["checked"])
    base=list(map(len,d["base"]))
    count=[0]*(n+m)
    times=row["times"]
    assert len(times)==len(row["tokens"])==len(base)==n+m
    emits=defaultdict(Counter)
    for i,ts in enumerate(times):
        target=q*c*(2 if m<=i<n else 1)
        assert len(ts)==target and ts==sorted(ts) and 0<ts[0]<=ts[-1]<=row["ms"]
        assert row["tokens"][i]==d["reference"][i][:base[i]+target]
        assert row["tokens"][i][:base[i]]==d["base"][i]
        for t in ts:
            emits[t][i]+=1

    # Every band of every slot must be overwritten once per change of owner.
    copies=row["transfers"]
    assert len(copies)==m*last*5
    events={}
    lastout=lastin=0
    for i,t,k,tx,rx,out,into in copies:
        key=i,t,k
        assert key not in events and k in range(-1,4)
        assert 0<=i<m and 1<=t<=last and out<=into
        assert lastout<=out and lastin<=into
        lastout,lastin=out,into
        assert into<=row["ms"]+1
        events[key]=(tx,rx,out,into)
    firsts=[]
    windows=[]
    private=0
    switches=iter(row["switches"])
    changes=next(switches,None)
    turns=[0]*n
    masks=[15]*m
    resume={i:p for i,p in enumerate(d["initial"][:n])}
    pending={i:compact(mode,p) for i,p in enumerate(d["initial"][n:],n)}
    copies_check=[]
    offered={}
    logged=[]
    hidden=deferred=0
    dropped=0
    pre=calls=issued=partial=0
    prev=0
    for tick,(at,owners,seen,depths,widths) in enumerate(row["trace"]):
        assert prev<at and sum(widths)>0 and len(seen)==m
        while changes and changes[0]<=at:
            when,slots,plan=changes
            assert prev<=when and slots and (not row["barrier"] or len(slots)==m)
            group={}
            for i,t,committed,left,kept,fetched,new in slots:
                assert t==turns[i]+1 and 1<=t<=2*c and i not in group
                x=i+(turns[i]%2)*n
                y=i+(t%2)*n
                if t>1:
                    assert q*(t//2)<=count[x]<=q*(t//2)+3
                elif finish:
                    assert count[x]==q*c and not left
                elif opening=="eager":
                    assert not tick and not count[x]
                elif opening=="one":
                    assert tick==1 and count[x]<=4
                elif opening=="wave":
                    assert 1<=count[x]<=4 and times[x][0]==prev
                elif opening=="paced":
                    assert 1<=tick<=1+i and count[x]<q
                    assert tick==1+i or count[x]>=q-4
                assert committed==base[x]+count[x] and fetched==base[y]+count[y]
                assert new==pending.pop(y) and kept==compact(mode,left)
                assert bool(left)==(t<last)
                if t==1 and opening=="eager":
                    assert left==d["initial"][i]
                if t>1:
                    assert events[i,t-1,-1][-1]<=when+1
                dropped+=sum(left)-sum(kept)
                pending[x]=kept
                resume[i]=new
                turns[i]=t
                masks[i]=0
                private+=payload(fetched,new)
                for k in range(-1,4):
                    tx,rx,out,into=events[i,t,k]
                    size=d["length"]*21120*(4 if k<0 else 32)
                    assert tx==size*(t==1 and not d["backed"])+(payload(committed,kept) if k<0 else 0)
                    assert rx==size+(payload(fetched,new) if k<0 else 0)
                    if t>1:
                        assert events[i,t-1,k][-1]<=when+1
                group[i]=t
                copies_check.append((i,t,-1))
                start=count[y]
                ts=times[y][start:start+q]
                assert ts and ts[0]>=when
                firsts.append(ts[0]-when)
                windows.append([v-when for v in ts])
            assert sorted(plan)==sorted([i,b] for i in group for b in range(4))
            check_plan(row["policy"],slots,plan)
            copies_check.extend((i,group[i],k) for i,k in plan if k not in offered.get((i,group[i]),[]))
            for i,t in group.items():
                offered.pop((i,t),None)
            changes=next(switches,None)
        assert not offered
        assert owners==turns[:m]
        assert len(widths)==len(depths)==n
        a=0
        for i,(p,num) in enumerate(zip(depths,widths)):
            logical=i+(turns[i]%2)*n
            if i in resume:
                assert resume.pop(i)==p
            assert p==sorted(p,reverse=True) and all(x in range(4) for x in p)
            assert 0<=num<=len(p)<=4
            assert len(p)+count[logical]<=len(times[logical])
            if i<m:
                mask=seen[i]
                if mask and turns[i]:
                    assert events[i,turns[i],-1][-1]<=at+1
                if donation and 0<turns[i]<last and mask==15 and p and p[0]==3:
                    t=turns[i]+1
                    eligible=count[logical]+1==q*(t//2)
                    if donation=="terminal" and t!=last or donation=="mid" and t==last:
                        eligible=False
                    if eligible:
                        cap={"free":4,"three":3,"two":2,"root":1,"terminal":4,"mid":3}[donation]
                        assert num==min(len(p),cap)
                        deferred+=len(p)-num
                        bands=[b for b in ([3,2,0,1] if row["policy"]=="head2" else [3,2,1,0])
                               if b not in p[:num]]
                        if bands:
                            offered[i,t]=bands
                            logged.append([tick,i,t,bands])
                            for k in bands:
                                assert events[i,t-1,k][-1]<=events[i,t,k][-2]+1
                                hidden+=int(events[i,t,k][-1]<row["read_events"][tick][0])
                                copies_check.append((i,t,k))
                assert 0<=mask<=15 and masks[i]&mask==masks[i]
                masks[i]=mask
                for dpt in range(4):
                    if turns[i] and mask>>dpt&1:
                        assert events[i,turns[i],dpt][-1]<=at+1
                assert all(mask>>dpt&1 for dpt in p[:num])
                if row["policy"]=="page" and mask!=15:
                    assert not num
                if turns[i] and count[logical]>=q*((turns[i]+1)//2):
                    assert not num
                if not turns[i]:
                    assert mask==15 and num==len(p) and opening!="eager"
                    if opening=="one":
                        assert not tick
                    if opening=="wave":
                        assert count[i]==0
                    if opening=="paced":
                        assert tick<=i and count[i]<q-4
                    if finish:
                        assert count[i]<q*c
            else:
                assert num==len(p)
            a+=p[:num].count(0)
            done=emits[at].pop(logical,0)
            assert int(3 in p[:num])<=done<=p[:num].count(3)
            if i<m and turns[i] and any(events[i,turns[i],band][-1]>at+1 for band in range(4)):
                partial+=done
            count[logical]+=done
        assert not emits.pop(at)
        issued+=sum(widths)
        pre+=a
        calls+=int(a>0)
        prev=at
    assert not offered and logged==row.get("offers",[])
    assert not changes and not emits and count==list(map(len,times))
    assert turns[:m]==[last]*m and len(windows)==last*m
    assert copies_check==[tuple(x[:3]) for x in copies]
    assert row["rows"]==dict(pre=pre,core=2*issued,head=issued)
    assert row["calls"]==dict(pre=calls,core=2*len(row["trace"]),head=len(row["trace"]))
    initial=sum(sum(p) for p in d["initial"][:n])+sum(sum(compact(mode,p)) for p in d["initial"][n:])
    assert row["stats"].get("waste",0)+8*sum(count)==2*(issued+initial-dropped)
    r=dict(ms=row["ms"],tokens_s=1000*sum(count)/row["ms"],ticks=len(row["trace"]),
           release=max(x[-2] for x in copies if x[1]==1),
           first_transfer=max(x[-1] for x in copies if x[1]==1),
           first_tick=row["trace"][0][0],mean1=mean(firsts),p95_1=p95(firsts),partial=partial,
           mean_finish=mean(ts[-1] for ts in times),
           down=sum(x[3] for x in copies),up=sum(x[4] for x in copies),private=private)
    for j in (2,4):
        xs=[ts[j-1] for ts in windows if len(ts)>=j]
        r["mean"+str(j)]=mean(xs)
        r["n"+str(j)]=len(xs)
    for label,subset in [("hot",times[m:n]),("rot",times[:m]+times[n:]),("B",times[n:])]:
        r[label+"_first"]=mean(ts[0] for ts in subset)
        r[label+"_finish"]=mean(ts[-1] for ts in subset)
        r[label+"_mean"]=mean(t for ts in subset for t in ts)
        gaps=[b-a for ts in subset for a,b in zip(ts,ts[1:])]
        r[label+"_gap95"]=p95(gaps)
        r[label+"_gapmax"]=max(gaps)
    for ff,g in product((200,300,500),(500,750,1000)):
        r[f"slo_{ff}_{g}"]=sum(ts[0]<=ff and max(b-a for a,b in zip(ts,ts[1:]))<=g
                                 for ts in times)
    if "donate" in row:
        r.update(offers=len(logged),ahead=sum(len(x[-1]) for x in logged),
                 done_early=hidden,deferred=deferred)
    if "read_events" in row:
        read=row["read_events"]
        assert len(read)==r["ticks"]
        assert all(0<=a<=b<=row["ms"]+1 for a,b in read)
        assert all(b<=u for (a,b),(u,v) in zip(read,read[1:]))
        r["gpu1"]=read[0][0]
        r["publish1"]=read[0][1]-read[0][0]
        r["publish_sum"]=sum(b-a for a,b in read)
        r["publish_max"]=max(b-a for a,b in read)
    return r


def audit(path):
    d=json.loads(path.read_text())
    assert d["status"]=="ok"
    assert d["n"]+d["m"]==len(set(d["inputs"]))==len(set(d["ids"]))
    keys=set(product(range(d["repeats"]),d["arms"],d.get("readouts",[""])))
    measures=defaultdict(list)
    for row in d["runs"]:
        style=row.get("readout","")
        keys.remove((row["rep"],row["arm"],style))
        measures[row["arm"]+(":"+style if style else "")].append(audit_run(d,row))
    assert not keys
    return dict(verified=sum(sum(map(len,row["times"])) for row in d["runs"]),
                changes=sum(sum(len(w[1]) for w in row["switches"]) for row in d["runs"]),
                means={k:{field:round(mean(v[field] for v in group),4) for field in group[0]}
                       for k,group in measures.items()})


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
