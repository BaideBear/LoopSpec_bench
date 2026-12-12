"""Real wall-clock replay of arrivals for primed Huginn sessions. Run via run.sh."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import triton
from document_engine import Engine
from frontier_bench import history
from rotation_bench import select,replace,warm
from rotation_readout import Readout
from traffic import profile,arm,setup,serve,checkpoints
from frontier import Node
from traffic_memory import Pool

HERE=Path(__file__).parent


@torch.inference_mode()
def bench(args):
    assert not args.output.exists()
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    n=meta["datasets"]["gsm8k"]
    assert 0<=args.hot<args.initial<=args.cap<=n and 4<=args.warm<=24
    assert args.repeats>=1 and len(set(args.arms))==len(args.arms)
    for name in args.arms:
        arm(name)
    arrivals,work=profile(args.seed,2*n,args.initial,args.hot,args.pattern)
    cfg=dict(cap=args.cap,initial=args.initial,hot=args.hot,seed=args.seed,pattern=args.pattern,
             length=args.length,backed=args.backed,tick_ms=args.tick_ms,copy_ms=args.copy_ms,
             n=n,warm=args.warm)
    cfg.update(stagger=args.stagger,committed=args.committed)
    stops,drop=checkpoints(cfg)
    b,origins=history(2*n,args.length,args.seed)
    blocks=[select(b,list(range(offset,offset+n))) for offset in (0,n)]
    e=Engine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=blocks[1])
    e.capture()
    print("warming second bank")
    bp,bt,br,brefs=warm(e,n,args.warm,n,max(work[n:]),stops[n:])
    replace(e,blocks[0],n)
    print("warming first bank")
    ap,at,ar,arefs=warm(e,n,args.warm,n,max(work[:n]),stops[:n])
    original=ar+br
    before=[r.depths() for r in original]
    for j in drop:
        # Snapshot packing is driven by the retained prefix of each path.
        # A committed-only resume starts at the last verified input.
        r=original[j]
        assert r.path[0].token==r.outputs[-1]
        r.path=[Node(r.outputs[-1])]
    refs=arefs+brefs
    tx=Pool(e,args.initial,[ap,bp],[at,bt],original)
    del at,bt
    read=Readout(e)
    data=dict(status="running",cfg=cfg,model=meta["model_manifest_sha256"],cohort=meta["cohort_sha256"],
              device=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
              ids=b.ids,inputs=b.fingerprints(),origins=origins,arrivals=arrivals,work=work,
              repeats=args.repeats,arms=args.arms,base=[r.outputs for r in original],
              stops=stops,committed_only=drop,pre_drop=before,
              initial=[r.depths() for r in original],reference=refs,
              sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                       for pattern in ("traffic*.py","rotation*.py","frontier*.py","document*.py")
                       for f in HERE.glob(pattern)},
              events=["decision_ms","immediate","after_step","offered_bands","masks","slot_path_width","visible_ms"],
              transfers=["slot","out","in","band","offered","down","up","released_ms","ready_ms"],runs=[])
    print("start",cfg,arrivals,work)
    def save():
        args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
    for rep in range(args.repeats):
        for name in args.arms if rep%2==0 else args.arms[::-1]:
            rs=setup(original,work)
            tx.init(rs,cfg)
            read.attach("direct",tx.start)
            row=serve(e,tx,rs,cfg,name,arrivals)
            row.update(rep=rep,read_events=read.report())
            data["runs"].append(row)
            bad=[i for i,r in enumerate(rs) if r.outputs!=refs[i][:r.limit]]
            row["match"]=not bad
            if bad:
                data["status"]="mismatch"
                save()
                raise RuntimeError(("R32 mismatch",bad))
            tx.verify(row["final"])
            row["checked"]=True
            save()
            print(rep,name,round(row["ms"],2),len(row["heads"]),sum(x[3]==-1 for x in row["transfers"]),
                  [round(t[0]-a) for t,a in zip(row["times"],arrivals)])
    data.update(status="ok",peak=torch.cuda.max_memory_allocated())
    save()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,default=111)
    p.add_argument("--length",type=int,default=768)
    p.add_argument("--initial",type=int,default=8)
    p.add_argument("--hot",type=int,default=2)
    p.add_argument("--cap",type=int,default=10)
    p.add_argument("--pattern",choices=["fast","spaced","burst"],default="fast")
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--tick-ms",type=float,default=40)
    p.add_argument("--copy-ms",type=float,default=50)
    p.add_argument("--stagger",action="store_true")
    p.add_argument("--committed",type=int,default=0)
    p.add_argument("--backed",action="store_true")
    p.add_argument("--arms",nargs="+",default=[
        "drain/page","drain/head2","q8/head2","urgent/page","urgent/head2",
        "boundary/head2","overlap/head2"])
    args=p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
