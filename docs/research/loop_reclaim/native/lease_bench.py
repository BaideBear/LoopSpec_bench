"""Matched private lanes, long histories, and graph shapes for all policies."""
import gc
from time import perf_counter
import argparse
import hashlib
import json
from pathlib import Path
import torch
import triton
from pool_memory import BandEngine as Engine,BandPool as WindowPool
from lease_runtime import serve
from lease_policy import ARMS
from pool_policy import LANES,FRAMES
from frontier_bench import history
from rotation_bench import select,replace,warm
from rotation_readout import Readout
from traffic import profile,setup,checkpoints
from frontier import Node

HERE=Path(__file__).parent


@torch.inference_mode()
def bench(args):
    assert not args.output.exists()
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    n=meta["datasets"]["gsm8k"]
    if args.horizon_ms is not None:
        assert args.horizon_ms>0 and args.pattern=="fast"
        assert args.population==48 and args.initial==args.cap==8
        n=args.population//2
    else:
        assert args.population is None
    assert 0<=args.hot<args.initial<=args.cap<=n and 4<=args.warm<=24
    assert args.repeats>=1 and len(set(args.arms))==len(args.arms)
    assert args.initial==args.cap==8 and args.hot==2
    assert all(name in ARMS for name in args.arms) and args.backed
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
    slots=args.cap
    assert 2*n%slots==0
    blocks=[select(b,list(range(j,j+slots))) for j in range(0,2*n,slots)]
    e=Engine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=blocks[-1],
             request_slots=slots,final_band=False)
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
    tx=WindowPool(e,args.initial,banks,states,original)
    del states
    def byte_size(xs):
        return sum(v.numel()*v.element_size() for v in xs)
    allocation=dict(slots=e.n,banks=count,rows=len(e.graphs["core"][1]),
                    prefix=byte_size(e.att.prefix),private=byte_size(e.att.private),
                    host_prefix=sum(map(byte_size,banks)),host_spill=byte_size(tx.saved_prefix),
                    live=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
    assert e.att.documents==e.n and e.n==slots
    allocation.update(frames=FRAMES,lanes=LANES,states=byte_size([e.embeds,e.states]),
                      scratch=byte_size(tx.rx.kv+tx.rx.pos+tx.tx.kv+tx.tx.pos),
                      indices=byte_size([e.swap_positions,e.swap_indices]),
                      mapping=byte_size([e.att.pages,e.att.routes]))
    print("allocation",allocation)
    read=Readout(e)
    names={"lease_bench.py","lease_runtime.py","lease_policy.py","pool_memory.py","pool_policy.py",
           "booking.py","mapped_engine.py","admission_forecast.py","horizon.py"}
    for pattern in ("traffic*.py","rotation*.py","frontier*.py","document*.py"):
        names.update(f.name for f in HERE.glob(pattern))
    data=dict(status="running",cfg=cfg,allocation=allocation,model=meta["model_manifest_sha256"],
              cohort=meta["cohort_sha256"],device=torch.cuda.get_device_name(),
              torch=torch.__version__,triton=triton.__version__,ids=b.ids,
              inputs=b.fingerprints(),origins=origins,arrivals=arrivals,work=work,
              repeats=args.repeats,arms=args.arms,base=[r.outputs for r in original],
              stops=stops,committed_only=drop,pre_drop=before,
              candidates=[[u.token for u in r.path] for r in original],
              initial=[r.depths() for r in original],reference=refs,
              sources={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in sorted(names)},
              events=["decision_ms","entrants","ready_count","moves","user_lane_path_width","end_ms"],
              transfers=["user","band","target","bytes","start_ms","ready_ms"],runs=[])
    print("start",cfg,args.arms)
    def save():
        args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
    for rep in range(args.repeats):
        for name in args.arms if rep%2==0 else args.arms[::-1]:
            rs=setup(original,work)
            tx.init(rs,cfg)
            read.attach("direct",tx.start)
            marks=[]
            def gc_stamp(phase,info):
                marks.append([perf_counter(),phase,info["generation"]])
            assert gc.isenabled()
            # Avoid running an arm-dependent old-generation collection
            # at the tenth timing. This cost is outside every timed arm.
            gc.collect()
            gc.callbacks.append(gc_stamp)
            try:
                row=serve(e,tx,rs,cfg,name,arrivals)
            finally:
                gc.callbacks.remove(gc_stamp)
            origin=row.pop("origin")
            row.update(rep=rep,read_events=read.report(),gc=[[(t-origin)*1000,s,h] for t,s,h in marks])
            data["runs"].append(row)
            bad=[i for i,r in enumerate(rs) if r.outputs!=refs[i][:r.limit]]
            row["match"]=not bad
            if bad:
                data["status"]="mismatch"
                save()
                raise RuntimeError(("R32 mismatch",bad))
            tx.verify(row)
            save()
            print(rep,name,round(row["ms"],2),len(row["preds"]),row["reloads"],len(row["drops"]))
    data.update(status="ok",peak=torch.cuda.max_memory_allocated())
    save()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--horizon-ms",type=int,default=4000)
    p.add_argument("--length",type=int,default=1024)
    p.set_defaults(population=48,initial=8,hot=2,cap=8,
                   pattern="fast",warm=12,tick_ms=40.,copy_ms=200/3,backed=True,stagger=True,committed=10)
    args=p.parse_args()
    args.arms=list(ARMS[args.offset:]+ARMS[:args.offset])
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
