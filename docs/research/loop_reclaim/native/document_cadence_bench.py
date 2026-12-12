"""Paired schedules on one Huginn graph family. Run only on the cluster."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import triton
from document_engine import Engine
from document_stream_bench import workload, schedule, reference, clear
from document_cadence import serve, POLICIES

HERE=Path(__file__).parent


@torch.inference_mode()
def benchmark(args):
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    n=meta["datasets"]["gsm8k"]
    assert args.count>=n and not args.count%n and 1<=args.slots<=n
    batch,limits=workload(args.seed,args.count,args.mode,args.skip)
    if args.steps:
        limits=[args.steps]*args.count
    need=max(len(s)+k-1 for s,k in zip(batch.suffixes,limits))
    assert min(limits)>=2 and need<=256
    tail=256 if args.mode in ("mixed","cold") or need>128 else (128 if need>64 else 64)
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
             "decode","pre","head","paused","delivered","groups","prefill2","decode2"],
        sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob("document_*.py")},
        runs=[])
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
    p.add_argument("--steps",type=int,default=0,help="uniform output count, zero for mixed lengths")
    p.add_argument("--slots",type=int,default=12)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--seed",type=int,default=1312)
    p.add_argument("--mode",choices=("varied","mixed","cold","short"),default="varied")
    p.add_argument("--patterns",nargs="+",default=["60"])
    p.add_argument("--policies",nargs="+",choices=POLICIES,default=list(POLICIES))
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args)
