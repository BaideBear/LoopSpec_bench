"""Huginn stream benchmark on n33, fixed exact graphs, no prior table."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace
import torch
import triton
from bench.common import digest, read_json
from document_engine import Engine
from document_inputs import Batch
from document_stream import serve, POLICIES
from document_prompt import serial_reference
from document_prior import proposal
from document_prompt_sweep import clear

HERE=Path(__file__).parent


def workload(seed,count,mode,skip=0):
    cohort=Path(os.environ["LOOP_ROOT"])/"runtime/data/loopspec_bench/cohort.json"
    records=read_json(cohort)["records"]
    rng=random.Random(seed)
    groups=[]
    for task in ("gsm8k","math500","humaneval"):
        group=[r for r in records if r["dataset"]==task and
               36<len(r["input_ids_by_model"]["huginn-3.5b"])<=128]
        rng.shuffle(group)
        groups.append(group)
    assert skip>=0 and all(len(g)>=skip+(count+2)//3 for g in groups)
    selected=[groups[i%3][skip+i//3] for i in range(count)]
    ids=[r["id"] for r in selected]
    sequences=[r["input_ids_by_model"]["huginn-3.5b"] for r in selected]
    assert all(digest(x)==r["input_sha256_by_model"]["huginn-3.5b"]
               for x,r in zip(sequences,selected,strict=True))
    lengths=([4,8,12,16,24,36]*count)[:count]
    limits=([12,16,24]*count)[:count]
    rng.shuffle(lengths)
    rng.shuffle(limits)
    if mode=="cold":
        lengths=list(map(len,sequences))
    if mode=="short":
        lengths=[4]*count
    if mode=="mixed":
        for i in range(0,count,4):
            lengths[i]=len(sequences[i])
    prefixes=[p[:-l] for p,l in zip(sequences,lengths)]
    suffixes=[p[-l:] for p,l in zip(sequences,lengths)]
    return Batch(ids,prefixes,list(range(count)),suffixes),limits


def schedule(pattern,count,seed):
    if pattern=="saturated":
        return [0.]*count
    rng=random.Random(339+seed)
    arrivals=[0.]
    while len(arrivals)<count:
        arrivals.append(round(arrivals[-1]+rng.expovariate(1./int(pattern)),5))
    return arrivals


def reference(engine,limits):
    # Use an independent teacher-forced path, one input position at a time.
    refs=[]
    for start in range(0,len(limits),engine.n):
        clear(engine)
        engine.bind({j:start+j for j in range(engine.n)})
        part=engine.batch.suffixes[start:start+engine.n]
        class Slice:
            defer=True
            batch=SimpleNamespace(suffixes=part)
            reset_stats=engine.reset_stats
            run=engine.run
        engine.split=True
        tokens=serial_reference(Slice(),max(limits[start:start+engine.n]))
        refs.extend(row[:limits[start+j]] for j,row in enumerate(tokens))
    return refs


@torch.inference_mode()
def benchmark(args):
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    n=meta["datasets"]["gsm8k"]
    assert args.count>=n and not args.count%n and 1<=args.slots<=n
    batch,limits=workload(args.seed,args.count,args.mode,args.skip)
    tail=256 if args.mode in ("mixed","cold") else 64
    engine=Engine(meta,tail=tail,width=4,joint=True,defer=True,stream_batch=batch)
    engine.capture()
    ref=reference(engine,limits)
    data=dict(status="running",model=meta["model_manifest_sha256"],cohort=meta["cohort_sha256"],
        seed=args.seed,skip=args.skip,mode=args.mode,slots=args.slots,capacity=engine.n*engine.width,
        tail=tail,device=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
        requests=args.count,ids=batch.ids,prefix=list(map(len,batch.docs)),
        suffix=list(map(len,batch.suffixes)),limits=limits,inputs=batch.fingerprints(),reference=ref,
        schedules={p:schedule(p,args.count,args.seed+args.skip) for p in args.patterns},
        policies=args.policies,repeats=args.repeats,ticks=["end_ms","residents","new","prefill",
             "decode","pre","head","paused","delivered"],
        sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob("document_*.py")},
        runs=[])
    if "mode24" in args.policies:
        data["calibration"]=proposal("private",batch.ids,data["model"])
        engine.modes=data["calibration"]["guesses"]
    ordered=[(p,m) for p in args.patterns for m in args.policies]
    for rep in range(args.repeats):
        for pattern,policy in ordered if rep%2==0 else ordered[::-1]:
            clear(engine)
            row=serve(engine,data["schedules"][pattern],limits,policy,slots=args.slots,
                      sync=torch.cuda.synchronize)
            row.update(pattern=pattern,rep=rep)
            data["runs"].append(row)
            print(rep,pattern,policy,row["ms"],row["calls"],row["stats"])
            if row["tokens"]!=ref:
                data["status"]="mismatch"
                args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
                raise RuntimeError([(i,j) for i,(a,b) in enumerate(zip(row["tokens"],ref))
                                    for j,(x,y) in enumerate(zip(a,b)) if x!=y][:12])
            args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
    data.update(status="ok",allocated_peak=torch.cuda.max_memory_allocated())
    args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--count",type=int,default=36)
    p.add_argument("--skip",type=int,default=0,help="leave out this many earlier shuffled prompts per dataset")
    p.add_argument("--slots",type=int,default=12)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--seed",type=int,default=1312)
    p.add_argument("--mode",choices=("varied","mixed","cold","short"),default="varied")
    p.add_argument("--patterns",nargs="+",default=["60"])
    p.add_argument("--policies",nargs="+",choices=POLICIES,default=["all","chunk16","wave","two"])
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args)
