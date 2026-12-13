"""Verify a fixed saved chain in ascending depth under one-band residency."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import torch
import triton

from frontier import Stream, Node, step
from frontier_bench import history
from rotation_bench import select, replace, warm
from rotation_memory import Scratch, Tail
from traffic_memory import snapshot
from window_engine import WindowEngine

HERE=Path(__file__).parent
GROUPS={"serial":(1,1,1),"first":(1,2),"pair":(2,1),"sweep":(3,),"full":(3,),"full_path":()}
UNIT=21120


def clean(e):
    for x in [*e.att.private,*e.att.storage,e.embeds,e.states]:
        x.fill_(float("nan"))
    torch.cuda.synchronize()


def execute(e,bank,snap,workspace,r,j,mode):
    # No slot in the eight-document store is readable by a scratch trial.
    # Every trial begins with all long and private states poisoned.
    clean(e)
    e.reset_stats()
    full=mode.startswith("full")
    slot=0 if full else e.n
    r.idx=slot
    c=len(r.outputs)
    path=r.depths()[:3]
    candidates=[v.token for v in r.path[:3]]
    start=perf_counter()
    size=snapshot(snap,e,r,workspace,False)
    b=132*j
    for gpu,host in zip(e.att.storage,bank,strict=True):
        if full:
            gpu[:132].copy_(host[b:b+132],non_blocking=True)
        else:
            gpu[-4:-2].copy_(host[b+130:b+132],non_blocking=True)
            gpu[-2:].copy_(host[b:b+2],non_blocking=True)
    size+=(132 if full else 4)*e.s*UNIT
    log=[]
    verified=[]
    times=[]
    stopped=False
    if mode=="full_path":
        # Same fixed proposals with a full slot. Advance every unfinished
        # position each wave. Read the final candidate of each depth once.
        for w in range(4):
            use=[i for i,x in enumerate(path) if x+w<4]
            active=[(slot,c+1+i,candidates[i],2+32*(path[i]+w)) for i in use]
            log.append([None,None,w,use])
            pre=[(a,b,t,0) for a,b,t,d in active if d==2]
            if pre:
                e.run("pre",pre)
            e.run("core",active)
            e.run("core",[(a,b,t,d+16) for a,b,t,d in active])
            head=[(a,b,t,130) for a,b,t,d in active if d==98]
            if not head:
                continue
            pred,=e.run("head",head)
            i=len(verified)
            verified.append(pred)
            stopped=i+1<len(path) and candidates[i+1]!=pred
            times.append(1000*(perf_counter()-start))
            if stopped or len(verified)==len(path):
                break
    for group in GROUPS[mode]:
        lo=len(verified)
        hi=min(lo+group,len(path))
        if hi==lo or stopped:
            break
        for d in range(path[hi-1],4):
            use=[i for i in range(lo,hi) if path[i]<=d]
            if not full:
                e.window=d
                for gpu,host in zip(e.att.storage,bank,strict=True):
                    u=b+2+32*d
                    gpu[-36:-4].copy_(host[u:u+32],non_blocking=True)
                size+=32*e.s*UNIT
            log.append([lo,hi,d,use])
            def rows(layer):
                return [(slot,c+1+i,candidates[i],layer) for i in use]
            if d==0:
                e.run("pre",rows(0))
            e.run("core",rows(2+32*d))
            e.run("core",rows(18+32*d))
        assert use==list(range(lo,hi))
        preds=e.run("head",rows(130))
        for i,pred in enumerate(preds,lo):
            verified.append(pred)
            if i+1<len(path) and candidates[i+1]!=pred:
                stopped=True
                break
        elapsed=1000*(perf_counter()-start)
        times.extend([elapsed]*(len(verified)-len(times)))
    assert verified and len(verified)==len(times)
    return dict(mode=mode,verified=verified,times=times,stop=stopped,host=size,steps=log,
                rows=dict(e.counts),calls=dict(e.calls),packs=dict(e.packs))


def resume(e,bank,r,j,row):
    # Outside timing. Bring the accepted tail to a complete slot and
    # regenerate two additional tokens. Stale speculative suffix is unreachable.
    if not row["mode"].startswith("full"):
        p=e.n*e.tail
        for gpu,host in zip(e.att.storage,bank,strict=True):
            gpu[:132].copy_(host[132*j:132*(j+1)],non_blocking=True)
        for t in e.att.private:
            z=t.view(132,e.att.slots,55,96)
            z[:,:e.tail].copy_(z[:,p:p+e.tail])
        for t in (e.embeds,e.states):
            t[:e.tail].copy_(t[p:p+e.tail])
    out=r.outputs+row["verified"]
    s=Stream(0,len(out)+2,[Node(out[-1])],outputs=out)
    while s.path:
        step(e,[s],[len(s.path)],Counter())
    return s.outputs[-2:]


@torch.inference_mode()
def bench(args):
    assert not args.output.exists() and args.count%8==0
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    batch,origins=history(args.count,args.length,args.seed)
    blocks=[select(batch,list(range(i,i+8))) for i in range(0,args.count,8)]
    e=WindowEngine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=blocks[0],
                   request_slots=8,final_band=True)
    e.capture()
    e.swap_positions=torch.arange(e.att.nreq*e.tail,device="cuda").reshape(e.att.nreq,e.tail)
    e.swap_indices=e.swap_positions[:,:,None]+torch.arange(132,device="cuda")*e.att.slots
    workspace=Scratch(e)
    data=dict(status="running",seed=args.seed,length=args.length,count=args.count,
              ids=batch.ids,inputs=batch.fingerprints(),origins=origins,
              model=meta["model_manifest_sha256"],cohort=meta["cohort_sha256"],
              gpu=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
              band=36*args.length*UNIT,capacity=len(e.graphs["core"][1]),groups=GROUPS,
              sources={f.name:sha256(f.read_bytes()).hexdigest()
                       for pattern in ("sweep_bench.py","document*.py","rotation*.py","frontier*.py",
                                       "window_engine.py","traffic_memory.py")
                       for f in HERE.glob(pattern)},trials=[])
    def save():
        args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
    for bi,block in enumerate(blocks):
        if bi:
            replace(e,block,8)
        bank,live,rs,refs=warm(e,8,12,8,8)
        snaps=[Tail(workspace) for _ in rs]
        for r,tail in zip(rs,snaps,strict=True):
            tail.move(e,r,workspace,True)
        torch.cuda.synchronize()
        del live
        for j,(r,ref) in enumerate(zip(rs,refs,strict=True)):
            trial=dict(j=8*bi+j,base=r.outputs,path=r.depths(),candidates=[x.token for x in r.path],
                       reference=ref,runs=[])
            data["trials"].append(trial)
            c=len(r.outputs)
            for rep in range(2):
                for mode in list(GROUPS)[::1 if rep==0 else -1]:
                    row=execute(e,bank,snaps[j],workspace,deepcopy(r),j,mode)
                    row["rep"]=rep
                    row["resumed"]=resume(e,bank,r,j,row)
                    trial["runs"].append(row)
                    n=len(row["verified"])
                    if row["verified"]+row["resumed"]!=ref[c:c+n+2]:
                        data["status"]="mismatch"
                        save()
                        raise RuntimeError((bi,j,mode,row["verified"],ref[c:c+n]))
            save()
            print("trial",trial["j"],trial["path"],len(row["verified"]))
    data.update(status="ok",peak=torch.cuda.max_memory_allocated())
    save()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--length",type=int,default=1024)
    p.add_argument("--count",type=int,default=16)
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(p.parse_args())
