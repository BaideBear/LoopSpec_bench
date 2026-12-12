"""Real sustained slot reuse on one n33 GPU with matched finite output counts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import torch
import triton
from bench.depth_probe import DenseTargetCache
from scripts.probe_huginn_trajectory import check_cache
from document_engine import Engine
from document_inputs import Batch
from document_prompt import serial_reference
from document_prompt_sweep import clear
from frontier import Node,Stream,step
from frontier_bench import history
from frontier_memory import Live,pinned
from rotation import setup,rotate,MODES,POLICIES,STARTS,DONATE
from rotation_memory import Exchange

HERE=Path(__file__).parent


def select(b,indices):
    return Batch([b.ids[i] for i in indices],[b.docs[i] for i in indices],
                 list(range(len(indices))),[b.suffixes[i] for i in indices])


def replace(e,b,m):
    # Overwrite the first m long histories in place. Every slot has its
    # own document at a fixed length, so captured routes never change.
    assert e.batch.docs[m:]==b.docs[m:] and all(len(x)==e.s for x in b.docs)
    assert list(e.owners)==list(range(e.n))
    layers=list(range(130))+[-1,-2]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for i,tokens in enumerate(b.docs[:m]):
            cache=DenseTargetCache()
            e.m(input_ids=torch.tensor([tokens],device="cuda"),num_steps=32,
                use_cache=True,past_key_values=cache,input_states=e.bank[:,:e.s].clone(),
                cache_position=torch.arange(e.s,device="cuda"))
            check_cache(cache,e.s,set(layers))
            for gpu,source in zip(e.att.prefix,(cache.key_cache,cache.value_cache)):
                for j,key in enumerate(layers):
                    gpu[132*i+j].copy_(source[key][0])
            del cache
    e.batch=b


def warm(e,m,w,take,steps,stops=None):
    clear(e)
    refs=serial_reference(e,w+steps)[:take]
    clear(e)
    e.split=False
    streams=[Stream(i,w+steps,[Node(t[0])]) for i,t in enumerate(e.batch.suffixes[:take])]
    stops=[w]*take if stops is None else stops
    assert len(stops)==take and 4<=min(stops)<=max(stops)<=w
    for u in range(max(stops)):
        active=[r for r,end in zip(streams,stops,strict=True) if u<end]
        step(e,active,[len(r.path) for r in active],Counter())
    assert all(r.outputs and r.outputs==ref[:len(r.outputs)] for r,ref in zip(streams,refs))
    bank=[pinned(x[:m*132]) for x in e.att.prefix]
    for host,gpu in zip(bank,e.att.prefix):
        host.copy_(gpu[:m*132],non_blocking=True)
    tail=Live(e,streams)
    tail.save()
    torch.cuda.synchronize()
    return bank,tail,streams,refs


def restore(tail):
    tail.restore()
    for _,_,workspace,_ in tail.parts:
        workspace.fill_(float("nan"))


def init(e,tx,a,b,rs):
    # B is initially inactive. Build its prescribed host snapshot and
    # poison all device state before putting A and the hot group back.
    clear(e)
    restore(b)
    for r in rs[e.n:]:
        tx.priv[1][r.idx].move(e,r,tx.tx,True)
    tx.tx.clear()
    tx.rx.clear()
    clear(e)
    tx.restore_prefix(0)
    restore(a)
    torch.cuda.synchronize()


def arm(s):
    v=s.split("/")
    donation=v.pop() if len(v)==4 else ""
    if donation and donation not in DONATE:
        raise ValueError(s)
    if len(v) not in (2,3) or v[0] not in MODES or v[1] not in POLICIES:
        raise ValueError(s)
    suffix=v[2] if len(v)==3 else "eager"
    if suffix!="group" and suffix not in STARTS:
        raise ValueError(s)
    return v[0],v[1],suffix=="group",("eager" if suffix=="group" else suffix),donation


@torch.inference_mode()
def bench(args):
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    n,m=meta["datasets"]["gsm8k"],args.slots
    q,c,w=args.quantum,args.rounds,args.warm
    assert 0<m<n and q>=4 and c>=1 and w>=4 and w+2*q*c<=64
    assert len(args.arms)==len(set(args.arms)) and args.repeats>=1
    for name in args.arms:
        opening=arm(name)[3]
        if opening=="finish":
            assert args.backed and c==1
        if opening not in ("eager","finish"):
            assert q>=5
    b,origins=history(n+m,args.length,args.seed)
    ba=select(b,list(range(n)))
    bb=select(b,list(range(n,n+m))+list(range(m,n)))
    e=Engine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=bb)
    e.capture()
    print("reference B")
    bp,bt,br,brefs=warm(e,m,w,m,c*q)
    replace(e,ba,m)
    print("reference A and resident")
    ap,at,ar,arefs=warm(e,m,w,n,2*c*q)
    original=ar+br
    refs=arefs+brefs
    assert all(not torch.equal(ap[0][132*i],bp[0][132*i]) for i in range(m))
    tx=Exchange(e,m,c,[ap,bp],args.backed)
    from rotation_readout import Readout
    read=Readout(e)
    data=dict(status="running",readouts=args.readouts,model=meta["model_manifest_sha256"],cohort=meta["cohort_sha256"],
              device=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
              ids=b.ids,inputs=b.fingerprints(),origins=origins,n=n,m=m,capacity=n*4,
              length=e.s,seed=args.seed,warm=w,quantum=q,rounds=c,backed=args.backed,
              repeats=args.repeats,arms=args.arms,base=[r.outputs for r in original],
              initial=[r.depths() for r in original],reference=refs,
              sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                       for pattern in ("rotation*.py","frontier*.py","document*.py")
                       for f in HERE.glob(pattern)},
              ticks=["cpu_ms","turns","masks","depths","counts"],
              changes=["slot","turn","old_count","old_depths","saved_depths","new_count","new_depths"],
              copies=["slot","turn","band","out_bytes","in_bytes","saved_ms","loaded_ms"],runs=[])
    print("start",data["initial"])
    def save():
        args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
    jobs=[(name,style) for name in args.arms for style in args.readouts]
    for rep in range(args.repeats):
        for name,style in jobs if rep%2==0 else jobs[::-1]:
            mode,policy,group,opening,donation=arm(name)
            rs=setup(original,n,m,q,c,mode)
            init(e,tx,at,bt,rs)
            read.attach(style,tx.start)
            row=rotate(e,tx,rs,m,q,c,mode,policy,group=group,opening=opening,donate=donation)
            row.update(rep=rep,arm=name,readout=style,read_events=read.report())
            data["runs"].append(row)
            row["match"]=all(r.outputs==ref[:r.limit] for r,ref in zip(rs,refs,strict=True))
            if not row["match"]:
                data["status"]="mismatch"
                save()
                raise RuntimeError([(i,len(r.outputs),r.limit) for i,(r,ref) in enumerate(zip(rs,refs))
                                    if r.outputs!=ref[:r.limit]])
            if rep==0:
                tx.verify(int(opening=="finish"))
                row["checked"]=True
            save()
            print(rep,name,style,row["ms"],len(row["trace"]),[round(t[0]) for t in row["times"][n:]])
    data.update(status="ok",peak=torch.cuda.max_memory_allocated())
    save()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,default=91)
    p.add_argument("--length",type=int,default=512)
    p.add_argument("--slots",type=int,default=6)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--quantum",type=int,default=8)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--backed",action="store_true")
    p.add_argument("--readouts",nargs="+",choices=("list","direct","pinned"),default=["direct"])
    p.add_argument("--arms",nargs="+",default=[mode+"/path" for mode in MODES])
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(a)
