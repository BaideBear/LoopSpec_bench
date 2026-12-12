"""Locked-output, wall-clock admission comparisons on several document layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
import triton

from bench.common import digest
from document_chain import Schedule, serve
from document_engine import Engine
from document_joint import Arm, joint_serve


HERE = Path(__file__).parent
ARMS = {
    "alignment": (Arm("now", checks=(4,6), wait=False), Arm("align", checks=(4,6)),
                  Arm("align16", checks=(4,)), Arm("no_review")),
    "mapping": (Arm("now", checks=(4,6), wait=False), Arm("align", checks=(4,6))),
}


def arrivals(pattern, n):
    if pattern == "burst":
        return [float((i//3)*110+(i%3)*4) for i in range(n)]
    if pattern == "sync":
        return [0.] * n
    if pattern == "poisson":
        rng = random.Random(20261213)
        times = [0.]
        for _ in range(n-1):
            times.append(round(times[-1]+rng.expovariate(1/35.), 5))
        return times
    if pattern == "regular":
        return [9.*i for i in range(n)]
    raise ValueError(pattern)


@torch.inference_mode()
def run(args):
    meta = json.loads((HERE/"sheet02/status.json").read_text())
    assert args.repeats >= 1 and 1 < args.steps <= 48
    eng = Engine(meta,tail=64,width=4,offset=args.offset,joint=True,workload=args.workload)
    eng.capture()
    batch = eng.batch
    sync = torch.cuda.synchronize
    ref = serve(eng, Schedule("ar",8,"now"),args.steps,0,width=1,sync=sync,solo=True)
    routes = {"natural":batch.owners}
    if args.workload == "copies":
        routes = {"copied":batch.owners, "shared":[0]*eng.n}
    profiles = ARMS["mapping" if args.workload == "copies" else "alignment"]
    data = dict(status="running", positions=args.steps, model=meta["model_manifest_sha256"],
                device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                workload=args.workload, offset=args.offset, repeats=args.repeats,
                arms=[p.name for p in profiles], patterns=args.patterns,
                sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in HERE.glob("document_*.py")},
                samples=batch.ids, input_digests=batch.fingerprints(), seeds=eng.seeds,
                doc_hashes=[digest(d) for d in batch.docs],
                doc_lengths=list(map(len,batch.docs)), suffix_lengths=eng.lengths,
                routes=routes, ar=ref, runs=[])
    order = [(a,b,c) for a in args.patterns for b in routes for c in profiles]
    for rep in range(args.repeats):
        for pattern, layout, arm in (order if not rep%2 else order[::-1]):
            eng.route(routes[layout])
            vector = arrivals(pattern,eng.n)
            out = joint_serve(eng,arm,args.steps,0.,sync=sync,arrivals=vector)
            out.update(rep=rep,pattern=pattern,layout=layout)
            data["runs"].append(out)
            args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")
            print(rep,pattern,layout,arm.name,out["ms"],out["completion"]["mean"],
                  out["first"]["p95"],out["ticks"],out["packs"]["core"])
            if out["tokens"] != ref["tokens"]:
                raise AssertionError("R32 mismatch")
    data.update(status="ok", peak_allocated_bytes=torch.cuda.max_memory_allocated())
    args.output.write_text(json.dumps(data,separators=(",",":"))+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--workload",choices=["mixed","private","copies","sheet"],required=True)
    p.add_argument("--offset",type=int,default=84)
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--patterns",nargs="+",default=["burst","poisson"])
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
