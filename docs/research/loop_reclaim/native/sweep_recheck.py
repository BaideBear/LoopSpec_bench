"""Repeat the one-band comparison with staggered pauses and separate attention rows."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import torch
import triton

from frontier_bench import history
from rotation_bench import select, replace, warm
from rotation_memory import Scratch, Tail
from sweep_bench import HERE, GROUPS as BASE, UNIT, execute, resume
from window_engine import WindowEngine

GROUPS={**BASE,"first_split":BASE["first"],"sweep_split":BASE["sweep"]}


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
    rng=random.Random(1897*args.seed+61)
    stops=[rng.randint(4,12) for _ in range(args.count)]
    data=dict(stops=stops,status="running",seed=args.seed,length=args.length,count=args.count,
              ids=batch.ids,inputs=batch.fingerprints(),origins=origins,
              model=meta["model_manifest_sha256"],cohort=meta["cohort_sha256"],
              gpu=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
              band=36*args.length*UNIT,capacity=len(e.graphs["core"][1]),groups=GROUPS,
              sources={f.name:sha256(f.read_bytes()).hexdigest()
                       for pattern in ("sweep_bench.py","sweep_recheck.py","document*.py","rotation*.py","frontier*.py",
                                       "window_engine.py","traffic_memory.py")
                       for f in HERE.glob(pattern)},trials=[])
    def save():
        args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
    for bi,block in enumerate(blocks):
        if bi:
            replace(e,block,8)
        bank,live,rs,refs=warm(e,8,12,8,8,stops[8*bi:8*(bi+1)])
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
                    e.split=mode.endswith("_split")
                    row=execute(e,bank,snaps[j],workspace,deepcopy(r),j,mode.removesuffix("_split"))
                    e.split=False
                    row["mode"]=mode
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
