"""n33 only. Partial history return and native Huginn self-speculation."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter
import torch
import triton
from bench.common import digest,read_json
from document_inputs import Batch
from document_engine import Engine
from document_prompt import serial_reference
from document_prompt_sweep import clear
from frontier import Node,Stream,POLICIES,order,step,resume
from frontier_memory import Snapshot,Transfer,Live

HERE=Path(__file__).parent


def history(n,length,seed):
    records=read_json(Path(os.environ["LOOP_ROOT"])/"runtime/data/loopspec_bench/cohort.json")["records"]
    ids,docs,anchors,origins=[],[],[],[]
    rng=random.Random(seed)
    pools=[]
    for name in ("gsm8k","math500","humaneval"):
        pool=[x for x in records if x["dataset"]==name]
        rng.shuffle(pool)
        pools.append(pool)
    for j in range(n):
        pool=pools[j%3]
        query=pool[j//3]
        context=pool[(n+2)//3:]
        rng.shuffle(context)
        parts=[query]
        tokens=[]
        for rec in [query,*context]:
            piece=rec["input_ids_by_model"]["huginn-3.5b"]
            assert digest(piece)==rec["input_sha256_by_model"]["huginn-3.5b"]
            if rec is not query:
                parts.insert(0,rec)
            else:
                assert len(piece)<=length+1
            tokens=piece+tokens
            if len(tokens)>=length+1:
                break
        assert len(tokens)>=length+1
        ids.append(query["id"])
        origins.append([r["id"] for r in parts])
        docs.append(tokens[-length-1:-1])
        anchors.append(tokens[-1:])
    b=Batch(ids,docs,list(range(n)),anchors)
    assert len(set(b.fingerprints()))==n
    return b,origins


def run(e,snap,requests,steps,policy,reference,rep):
    e.reset_stats()
    snap.reset(e)
    reqs=deepcopy(requests)
    stats=Counter()
    base=[len(r.outputs) for r in reqs]
    for r,k in zip(reqs,base):
        r.limit=k+steps
        r.sent=[]
    m=snap.m
    transfer=Transfer(snap)
    start=perf_counter()
    def clock():
        return (perf_counter()-start)*1000
    seq=order(policy,[r.depths() for r in reqs[:m]])
    transfer.begin(seq)
    trace=resume(e,reqs,m,policy,seq,transfer,stats,clock)
    ms=clock()
    assert all(len(r.sent)==steps for r in reqs)
    row=dict(policy=policy,rep=rep,order=seq,transfer=transfer.times(),ms=round(ms,4),
             trace=trace,rows=e.counts,calls=e.calls,stats=dict(stats),
             times=[[round(t,4) for t in r.sent] for r in reqs],
             tokens=[r.outputs for r in reqs])
    if rep==0:
        snap.check()
        row["history_verified"]=True
    row["match"]=all(r.outputs==reference[i][:r.limit] for i,r in enumerate(reqs))
    return row


def variants(reqs,m,replay=False):
    """CPU metadata is retained only for the indicated in-flight positions."""
    out={}
    modes=("restart","root","hint","chain")
    if replay:
        modes+=("ids","root_ids","pair_ids")
    for mode in modes:
        rs=deepcopy(reqs)
        for r in rs[:m]:
            assert r.path[0].token==r.outputs[-1]
            if mode=="restart":
                r.path=[Node(r.outputs[-1])]
            elif mode=="root":
                r.path=r.path[:1]
            elif mode=="hint":
                r.path=r.path[:1]+[Node(x.token) for x in r.path[1:2]]
            elif mode.endswith("ids"):
                count={"ids":0,"root_ids":1,"pair_ids":2}[mode]
                r.path=r.path[:count]+[Node(x.token) for x in r.path[count:]]
                r.tied=True
        out[mode]=rs
    return out


def store_variants(e,snap,cases):
    plans={}
    meta={}
    for name,rs in cases.items():
        private=Live(e,rs[:snap.m])
        snap.cold=private
        saved=snap.freeze()
        plans[name]=private
        meta[name]=dict(save_ms=round(saved,4),private=private.size(),
                        paths=[r.depths() for r in rs])
        for _,_,stage,_ in private.parts:
            stage.fill_(float("nan"))
    return plans,meta


@torch.inference_mode()
def bench(args):
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    n=meta["datasets"]["gsm8k"]
    assert 1<=args.cold<=n
    assert 4<=args.warm and 8<=args.steps and args.warm+args.steps<=64
    b,sources=history(n,args.length,args.seed)
    e=Engine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=b)
    e.capture()
    clear(e)
    refs=serial_reference(e,args.warm+args.steps)
    clear(e)
    e.split=False
    reqs=[Stream(i,args.warm+args.steps,[Node(t[0])]) for i,t in enumerate(b.suffixes)]
    stats=Counter()
    # Optional pressure stress: before preemption, the per-request quota
    # cycles through one to four rows. After preemption all queues are equal.
    quotas=[1+i%4 if args.pressure else 4 for i in range(n)]
    for _ in range(args.warm):
        step(e,reqs,[min(len(r.path),q) for r,q in zip(reqs,quotas)],stats)
    assert all(r.outputs and r.outputs==refs[i][:len(r.outputs)] for i,r in enumerate(reqs))
    w=max(len(r.outputs)+len(r.path) for r in reqs)
    assert w<=args.warm+1
    snap=Snapshot(e,args.cold,w)
    if args.ablate:
        cases=variants(reqs,args.cold,args.replay)
        slabs,meta_cases=store_variants(e,snap,cases)
        save_ms=meta_cases["chain"]["save_ms"]
        snap.bytes["private"]=slabs["chain"].size()
    else:
        save_ms=snap.freeze()
        cases={"all":reqs}
        slabs={"all":snap.cold}
        meta_cases={}
    data=dict(status="running",model=meta["model_manifest_sha256"],cohort=meta["cohort_sha256"],
              device=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
              ids=b.ids,inputs=b.fingerprints(),origins=sources,n=n,cold=args.cold,
              length=args.length,seed=args.seed,warm=args.warm,quotas=quotas,steps=args.steps,private_width=w,
              repeats=args.repeats,policies=args.policies,bytes=snap.bytes,save_ms=round(save_ms,4),
              paths=[r.depths() for r in reqs],pending=[[c.token for c in r.path] for r in reqs],
              base=[r.outputs for r in reqs],reference=refs,
              sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                       for pattern in ("frontier*.py","document*.py") for f in HERE.glob(pattern)},
              ticks=["cpu_ms","bands_at_issue","depths","counts","bands_after"],runs=[])
    jobs=[(name,p) for p in args.policies for name in cases]
    data["snapshots"]=meta_cases
    def write():
        args.out.write_text(json.dumps(data,separators=(",",":"))+"\n")
    print("frozen",data["paths"],data["bytes"],save_ms)
    for rep in range(args.repeats):
        for mode,policy in jobs if rep%2==0 else jobs[::-1]:
            snap.cold=slabs[mode]
            row=run(e,snap,cases[mode],args.steps,policy,refs,rep)
            row["snapshot"]=mode
            # Keep no payload in unused staging buffers across trials.
            for _,_,stage,_ in snap.cold.parts:
                stage.fill_(float("nan"))
            data["runs"].append(row)
            print(rep,mode,policy,row["ms"],row["transfer"][-1],[round(t[0]) for t in row["times"][:args.cold]])
            if not row["match"]:
                data["status"]="mismatch"
                write()
                raise RuntimeError("output mismatch with single-position reference")
            write()
    data.update(status="ok",peak=torch.cuda.max_memory_allocated())
    write()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--replay",action="store_true",help="add token-only restarts, implies --ablate")
    p.add_argument("--ablate",action="store_true")
    p.add_argument("--pressure",action="store_true")
    p.add_argument("--seed",type=int,default=71)
    p.add_argument("--length",type=int,default=1024)
    p.add_argument("--cold",type=int,default=4)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--policies",choices=POLICIES,nargs="+",default=list(POLICIES))
    args=p.parse_args()
    args.ablate=args.replay or args.ablate
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
