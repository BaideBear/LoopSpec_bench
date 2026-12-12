"""Measure speculative chain service with a single multi-role output pass."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import torch
import triton
from document_engine import Engine
from document_chain import Schedule, serve
from audit import read

HERE = Path(__file__).parent
from document_joint import Arm, joint_serve
PROFILES = {
    "independent": [
        Arm("joint"), Arm("immediate-both",checks=(4,6),wait=False),
        Arm("both-small",checks=(4,6),joint=False,narrow=True),
        Arm("both-split",checks=(4,6),joint=False),
        Arm("both",checks=(4,6)),
        Arm("check16",checks=(4,)),
    ],
    "joint": [
        Arm("split", joint=False), Arm("joint"), Arm("check16",checks=(4,)),
        Arm("check24",checks=(6,)), Arm("both",checks=(4,6)),
        Arm("both-split",checks=(4,6),joint=False),
        Arm("immediate-both",checks=(4,6),wait=False),
    ],
}


@torch.inference_mode()
def benchmark(args):
    sheet = HERE / "sheet02"
    traces = read(sheet)
    meta = json.loads((sheet / "status.json").read_text())
    engine = Engine(meta, tail=64, width=4, offset=args.offset, joint=True)
    engine.capture()
    if not args.offset:
        assert engine.seeds == [traces[k][0]["current_input_token"] for k in engine.ids]
    assert args.repeats >= 1
    sync = torch.cuda.synchronize
    ref = serve(engine, Schedule("ar",8,"now"), args.steps, 0, width=1, sync=sync, solo=True)
    policies = PROFILES[args.profile]
    small = None
    if any(p.narrow for p in policies):
        engine.narrow = True
        small = serve(engine, Schedule("ar",8,"now"), args.steps, 0, width=1, sync=sync, solo=True)
        engine.narrow = False
        print("identical final predictions across capacities", ref["tokens"] == small["tokens"])
    data = dict(status="running", ar_small=small, positions=args.steps, model=meta["model_manifest_sha256"],
                gpu=torch.cuda.get_device_name(), samples=engine.ids,
                document=engine.document, document_tokens=engine.s, offset=args.offset, torch=torch.__version__,
                triton=triton.__version__, seeds=engine.seeds,
                sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in HERE.glob("document_*.py")},
                arms=[asdict(p) for p in policies], repeats=args.repeats,
                intervals=args.spacing, ar_solo=ref, runs=[])
    for rep in range(args.repeats):
        for spacing in (args.spacing if rep % 2 == 0 else args.spacing[::-1]):
            for policy in (policies if rep % 2 == 0 else policies[::-1]):
                r = joint_serve(engine, policy, args.steps, spacing, sync=sync)
                r["rep"] = rep
                data["runs"].append(r)
                args.output.write_text(json.dumps(data,separators=(",",":")) + "\n")
                print(rep, spacing, policy.name, r["ms"], r["ticks"], r["packs"]["core"],
                      r["calls"]["head"], r["waste"], r["first"]["p95"])
                target = small if policy.narrow else ref
                if r["tokens"] != target["tokens"]:
                    raise AssertionError("AR disagreement")
    data["status"] = "ok"
    args.output.write_text(json.dumps(data,separators=(",",":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--offset",type=int, default=0)
    p.add_argument("--steps",type=int, default=24)
    p.add_argument("--spacing",nargs="+",type=float,default=[9.])
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--profile",choices=PROFILES, default="joint")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args)
