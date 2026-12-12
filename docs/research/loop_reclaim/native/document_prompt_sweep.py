"""End-to-end query suffix prefill and decode on a resident document cache hit."""
from pathlib import Path
import argparse
import hashlib
import json
import torch
from document_engine import Engine
from document_prior import proposal
from document_layout import arrivals
from document_prompt import PromptBatch, serial_reference

HERE = Path(__file__).parent
ARMS = dict(barrier=(32,False,False), early=(8,False,False), midpoint=(16,False,False),
            freeze=(8,True,False), slack=(8,False,True))


DEFAULT_ARMS = list(ARMS)
ARMS.update(
    protected=(16,False,False,True,False),
    piggyback=(16,False,False,False,True),
    guarded=(16,False,False,True,True),
    protected_barrier=(32,False,False,True,False),
    last=(24,False,False,False,False),
    w1=(16,False,False,True,False,1),
    w4=(16,False,False,True,False,4),
    w8=(16,False,False,True,False,8),
    w16=(16,False,False,True,False,16),
    lazy8=(16,False,False,True,True,8),
    prior=(32,False,False),
    prior_protected=(32,False,False,True,False),
    prior_repair=(16,False,False,True,False),
    prior_extend=(16,False,False,True,False),
    prior_rescue=(16,False,False,True,False),
)


def clear(engine):
    # Poison all per-request persistent buffers before each independent run.
    for buf in [*engine.att.private,engine.states,engine.embeds]:
        buf.fill_(float("nan"))
    torch.cuda.synchronize()


@torch.inference_mode()
def main(args):
    meta = json.loads((HERE/"sheet02/status.json").read_text())
    engine = Engine(meta,tail=128 if args.workload=="cold" else 64,width=4,offset=args.offset,joint=True,
                    workload=args.workload,defer=True)
    assert max(map(len,engine.batch.suffixes)) + args.steps-1 <= engine.tail
    engine.capture()
    clear(engine)
    ref = serial_reference(engine,args.steps)
    b = engine.batch
    data = dict(status="running", model=meta["model_manifest_sha256"], gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,offset=args.offset,workload=args.workload,
                documents=list(map(len,b.docs)), owners=b.owners, samples=b.ids,
                suffix_lengths=list(map(len,b.suffixes)), inputs=b.fingerprints(),
                steps=args.steps, repeats=args.repeats, patterns=args.patterns, arms=args.arms,
                reference=ref, sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in HERE.glob("document_*.py")},runs=[])
    if any(k.startswith("prior") for k in args.arms):
        data["calibration"] = proposal(args.workload,b.ids,data["model"])
    order = [(pattern,key) for pattern in args.patterns for key in args.arms]
    for rep in range(args.repeats):
        for pattern,key in order if rep%2==0 else order[::-1]:
            clear(engine)
            depth,freeze,limit,*opt = ARMS[key]
            protect, piggyback = opt[:2] or (False,False)
            window = opt[2] if len(opt)>2 else 0
            priors = data["calibration"]["guesses"] if key.startswith("prior") else None
            trial = PromptBatch(engine,depth,freeze=freeze,limit=limit,protect=protect,
                                piggyback=piggyback,window=window,priors=priors,
                                hold_first=key=="prior_extend",stop_at_first=key=="prior_rescue")
            row = trial.bench(arrivals(pattern,engine.n),args.steps,torch.cuda.synchronize)
            row.update(name=key,pattern=pattern,rep=rep)
            data["runs"].append(row)
            args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
            print(rep,pattern,key,row["ms"],row["first"]["mean"],row["completion"]["mean"],
                  row["calls"],row["prefill_traces"])
            if row["tokens"] != ref:
                raise RuntimeError("Teacher-forced AR mismatch")
    data["status"]="ok"
    args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--offset",type=int,default=84)
    p.add_argument("--workload",choices=["mixed","sheet","private","cold"],default="mixed")
    p.add_argument("--steps",type=int,default=12)
    p.add_argument("--patterns",nargs="+",default=["burst","poisson"])
    p.add_argument("--arms",nargs="+",choices=list(ARMS),default=DEFAULT_ARMS)
    p.add_argument("--repeats",type=int,default=2)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
