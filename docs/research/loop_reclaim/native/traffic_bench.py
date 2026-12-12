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
    if args.horizon_ms is not None:
        assert args.horizon_ms>0 and args.physical and args.pattern=="fast"
        assert args.population==48 and args.initial==args.cap==8
        n=args.population//2
    else:
        assert args.population is None
    assert 0<=args.hot<args.initial<=args.cap<=n and 4<=args.warm<=24
    assert args.repeats>=1 and len(set(args.arms))==len(args.arms)
    pool_class=Pool
    if args.final_band:
        from band import ARMS,MODES,serve as band_serve
        from band_memory import BandPool
        pool_class=BandPool
        assert args.physical and args.initial==args.cap and args.hot<args.cap
        assert all(name in ARMS for name in args.arms)
    else:
        for name in args.arms:
            arm(name)
    arrivals,work=profile(args.seed,2*n,args.initial,args.hot,args.pattern)
    cfg=dict(cap=args.cap,initial=args.initial,hot=args.hot,seed=args.seed,pattern=args.pattern,
             length=args.length,backed=args.backed,tick_ms=args.tick_ms,copy_ms=args.copy_ms,
             n=n,warm=args.warm)
    if args.horizon_ms is not None:
        from horizon import arrivals as timed_arrivals
        cfg["horizon_ms"]=args.horizon_ms
        arrivals=timed_arrivals(args.seed,2*n,args.initial,args.horizon_ms)
    cfg.update(stagger=args.stagger,committed=args.committed)
    stops,drop=checkpoints(cfg)
    b,origins=history(2*n,args.length,args.seed)
    slots=args.cap if args.physical else n
    assert 2*n%slots==0
    blocks=[select(b,list(range(j,j+slots))) for j in range(0,2*n,slots)]
    e=Engine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=blocks[-1],
             request_slots=slots,final_band=args.final_band)
    e.capture()
    count=len(blocks)
    banks,states,starts,references=([None]*count for _ in range(4))
    for i in reversed(range(count)):
        if i!=count-1:
            replace(e,blocks[i],slots)
        print("warming bank",i)
        interval=slice(i*slots,(i+1)*slots)
        banks[i],states[i],starts[i],references[i]=warm(
            e,slots,args.warm,slots,max(work[interval]),stops[interval])
    original=[r for group in starts for r in group]
    before=[r.depths() for r in original]
    for j in drop:
        # Snapshot packing is driven by the retained prefix of each path.
        # A committed-only resume starts at the last verified input.
        r=original[j]
        assert r.path[0].token==r.outputs[-1]
        r.path=[Node(r.outputs[-1])]
    refs=[r for group in references for r in group]
    tx=pool_class(e,args.initial,banks,states,original)
    del states
    def byte_size(xs):
        return sum(v.numel()*v.element_size() for v in xs)
    allocation=dict(slots=e.n,banks=count,rows=len(e.graphs["core"][1]),
                    prefix=byte_size(e.att.prefix),private=byte_size(e.att.private),
                    host_prefix=sum(map(byte_size,banks)),host_spill=byte_size(tx.saved_prefix),
                    live=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
    assert e.att.documents==e.n and e.n==slots
    if args.final_band:
        allocation.update(final_band=34*args.length*21120,
                          extra_tail=133*e.tail*21120,logical=e.att.nreq,
                          extra_routes=e.att.routes.element_size()*2,
                          extra_indices=133*e.tail*e.swap_indices.element_size())
    print("allocation",allocation)
    read=Readout(e)
    data=dict(status="running",cfg=cfg,allocation=allocation,model=meta["model_manifest_sha256"],cohort=meta["cohort_sha256"],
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
    data["sources"]["admission_forecast.py"]=hashlib.sha256((HERE/"admission_forecast.py").read_bytes()).hexdigest()
    if args.horizon_ms is not None:
        data["sources"]["horizon.py"]=hashlib.sha256((HERE/"horizon.py").read_bytes()).hexdigest()
    if args.final_band:
        for name in ("band.py","band_memory.py"):
            data["sources"][name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    print("start",cfg,arrivals,work)
    def save():
        args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
    for rep in range(args.repeats):
        for name in args.arms if rep%2==0 else args.arms[::-1]:
            rs=setup(original,work)
            tx.init(rs,cfg)
            read.attach("direct",tx.start)
            runner=band_serve if args.final_band and name in MODES else serve
            row=runner(e,tx,rs,cfg,name,arrivals)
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
    p.add_argument("--final-band",action="store_true")
    p.add_argument("--population",type=int)
    p.add_argument("--horizon-ms",type=int)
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
    p.add_argument("--physical",action="store_true",help="Make the physical KV pool and graph match --cap")
    p.add_argument("--stagger",action="store_true")
    p.add_argument("--committed",type=int,default=0)
    p.add_argument("--backed",action="store_true")
    p.add_argument("--arms",nargs="+",default=[
        "drain/page","drain/head2","q8/head2","urgent/page","urgent/head2",
        "boundary/head2","overlap/head2"])
    args=p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
