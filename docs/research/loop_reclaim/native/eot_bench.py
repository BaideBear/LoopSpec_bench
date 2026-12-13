"""Huginn natural-stop experiment. Never give the scheduler the serial results."""
import gc
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import sys

import torch
import triton

from eot_inputs import inputs,HERE,STOP,digest
from eot_policy import settings,advance
from eot_runtime import serve
from pool_memory import BandEngine,BandPool
from rotation_readout import Readout
from rotation_bench import replace,select
from document_prompt import serial_reference
from document_prompt_sweep import clear
from frontier import Stream,Node
from frontier_memory import Live,pinned
from horizon import arrivals


def sources():
    names={"pool_memory.py","pool_policy.py","mapped_engine.py","booking.py","admission_forecast.py",
           "spend_admit.py","lease_policy.py","horizon.py","eot_bench.py","eot_inputs.py",
           "eot_policy.py","eot_runtime.py"}
    for pattern in ("rotation*.py","traffic*.py","frontier*.py","document*.py"):
        names.update(x.name for x in HERE.glob(pattern))
    return {name:digest(HERE/name) for name in sorted(names)}


def warm(e,stages,total):
    clear(e)
    refs=serial_reference(e,total)
    for seq in refs:
        t=next((i+1 for i,y in enumerate(seq) if y in STOP),total)
        del seq[t:]
    clear(e)
    e.split=False
    streams=[Stream(i,total,[Node(q[0])]) for i,q in enumerate(e.batch.suffixes)]
    for r in streams:
        r.stop=False
    # At most three warm graph steps. No R32 token has been emitted,
    # so even an immediate EOS stays in the measured population.
    old=e.run
    heads=[]
    def record(name,rows):
        values=old(name,rows)
        if name=="head":
            heads.append(values)
        return values
    e.run=record
    try:
        for i in range(max(stages)):
            active=[r for r,t in zip(streams,stages,strict=True) if t>i]
            advance(e,active,[len(r.path) for r in active],Counter(),perf_counter)
    finally:
        e.run=old
    assert all(not r.outputs and r.path for r in streams)
    bank=[pinned(buf[:8*132]) for buf in e.att.prefix]
    for host,gpu in zip(bank,e.att.prefix,strict=True):
        host.copy_(gpu[:8*132],non_blocking=True)
    tail=Live(e,streams)
    tail.save()
    torch.cuda.synchronize()
    return bank,tail,streams,refs,heads


@torch.inference_mode()
def bench(target,n,span):
    assert not target.exists()
    cfg=settings(n)
    cfg.update(horizon_ms=span,cap=8,backed=True)
    timeline=arrivals(cfg["seed"],cfg["n"],8,span)
    b,info=inputs(n)
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    blocks=[select(b,list(range(i,i+8))) for i in range(0,cfg["n"],8)]
    e=BandEngine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=blocks[-1],
                 request_slots=8,final_band=False)
    e.capture()
    count=len(blocks)
    banks,states,starts,references,pre=([None]*count for _ in range(5))
    for i in reversed(range(count)):
        if i!=count-1:
            replace(e,blocks[i],8)
        print("warm",i)
        banks[i],states[i],starts[i],references[i],pre[i]=warm(
            e,cfg["warm"][8*i:8*i+8],cfg["max_tokens"])
    original=[r for group in starts for r in group]
    refs=[r for group in references for r in group]
    tx=BandPool(e,8,banks,states,original)
    del states
    def size(xs):
        return sum(x.numel()*x.element_size() for x in xs)
    allocation=dict(frames=36,lanes=10,rows=len(e.graphs["core"][1]),prefix=size(e.att.prefix),
                    private=size(e.att.private),host_prefix=sum(map(size,banks)),
                    states=size([e.embeds,e.states]),live=torch.cuda.memory_allocated())
    read=Readout(e)
    d=dict(n=n,cfg=cfg,status="running",model=meta["model_manifest_sha256"],cohort=meta["cohort_sha256"],
           device=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
           allocation=allocation,sources=sources(),ids=b.ids,inputs=b.fingerprints(),
           anchors=[x[0] for x in b.suffixes],warm_preds=pre,reference=refs,arrivals=timeline,
           candidates=[[node.token for node in r.path] for r in original],
           initial=[r.depths() for r in original],marked=[r.stop for r in original],
           events=["decision_ms","entrants","completed","loads","user_lane_path_width","end_ms","marked"],
           runs=[])
    print("population",len(refs),"stop",sum(t[-1] in STOP for t in refs),"tokens",sum(map(len,refs)))
    def save():
        target.write_text(json.dumps(d,separators=(",",":"))+"\n")
    for rep in range(cfg["repeats"]):
        for name in cfg["arms"][::1-2*rep]:
            rs=deepcopy(original)
            tx.init(rs,cfg)
            read.attach("direct",tx.start)
            gc.collect()
            row=serve(e,tx,rs,cfg,name,timeline)
            row.pop("origin")
            row.update(rep=rep,read_events=read.report(),match=row["tokens"]==refs)
            d["runs"].append(row)
            if not row["match"]:
                d["status"]="mismatch"
                save()
                raise RuntimeError(("R32 mismatch",[j for j in range(len(rs)) if rs[j].outputs!=refs[j]]))
            tx.verify(row)
            save()
            print(rep,name,round(row["ms"],1),len(row["preds"]),len(row["drops"]),row["reloads"])
    d.update(status="ok",peak=torch.cuda.max_memory_allocated())
    save()


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
