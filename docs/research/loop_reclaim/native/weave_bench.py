"""Measure fixed-volume and uniform representation policies alongside native Huginn decoding."""
from copy import deepcopy
import gc
import json
from pathlib import Path
import sys
import torch
import triton

from eot_bench import sources as base_sources,warm
from eot_inputs import HERE,STOP,digest
from horizon import arrivals
from pool_memory import BandEngine
from rotation_bench import select
from rotation_readout import Readout
from weave_policy import batch,cfg_for
from weave_device import Restores,capture,checkpoint,measure


def sources():
    names=("folded_kv.py","pace_fifo.py","pace_bench.py","weave_bench.py","weave_device.py","weave_policy.py")
    return base_sources()|{f:digest(HERE/f) for f in names}


@torch.inference_mode()
def bench(target,n,rate):
    assert not target.exists()
    cfg=cfg_for(n,rate)
    span=cfg["horizon_ms"]
    timeline=arrivals(cfg["seed"],cfg["n"],8,span)
    b,info=batch(n)
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    blocks=[select(b,list(range(i,i+8))) for i in range(0,cfg["n"],8)]
    e=BandEngine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=blocks[0],
                 request_slots=8,final_band=False)
    e.capture()
    count=len(blocks)
    banks,states,starts,references,pre=([None]*count for _ in range(5))
    activations=[None]*count
    saves=[]
    for i in range(count):
        if i:
            stage,prefill_ms=capture(e,blocks[i])
        print("warm",i)
        banks[i],states[i],starts[i],references[i],pre[i]=warm(
            e,cfg["warm"][8*i:8*i+8],cfg["max_tokens"])
        if i:
            activations[i],data=checkpoint(e,stage,banks[i],starts[i],i,cfg["seed"])
            saves.append(data|dict(prefill_capture_ms=prefill_ms))
            del stage
    original=[r for group in starts for r in group]
    refs=[r for group in references for r in group]
    tx=Restores(e,8,banks,states,original)
    tx.workspace()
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
           runs=[],checkpoint=saves,host_activations=size(activations[1:]),
           staging=tx.stage.nbytes,setup_peak=torch.cuda.max_memory_allocated())
    print("population",len(refs),"stop",sum(t[-1] in STOP for t in refs),"tokens",sum(map(len,refs)))
    def save():
        target.write_text(json.dumps(d,separators=(",",":"))+"\n")
    for rep in range(cfg["repeats"]):
        for name in cfg["arms"][::1-2*rep]:
            rs=deepcopy(original)
            tx.init(rs,cfg)
            read.attach("direct",tx.start)
            gc.collect()
            row=measure(e,tx,rs,cfg,name,timeline,activations)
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
    d.update(status="ok",peak=max(r["peak"] for r in d["runs"]))
    save()


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
