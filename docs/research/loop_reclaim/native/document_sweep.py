"""Test whether limiting birth times modulo R32 survives missed predictions."""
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
PROFILES = {
    "heldout": [
        Schedule("wait8", 2, "wait"), Schedule("wait12", 3, "wait"),
        Schedule("relock12", 3, "wait", relock=True), Schedule("wait16", 4, "wait"),
        Schedule("cycle", 0, "clock", (0,3,6)), Schedule("cycle-alt", 0, "clock", (0,2,5)),
    ],
    "survey": [
        Schedule("now8", 2, "now"), Schedule("wait8", 2, "wait"),
        Schedule("now12", 3, "now"), Schedule("wait12", 3, "wait"),
        Schedule("wait16", 4, "wait"), Schedule("cycle", 0, "clock", (0,3,6)),
        Schedule("cycle-alt", 0, "clock", (0,2,5)),
        Schedule("now4-cap", 1, "now"),
    ],
}


@torch.inference_mode()
def benchmark(args):
    sheet = HERE / "sheet02"
    traces = read(sheet)
    meta = json.loads((sheet / "status.json").read_text())
    engine = Engine(meta, tail=64, width=4, offset=args.offset)
    engine.capture()
    if not args.offset:
        assert engine.seeds == [traces[k][0]["current_input_token"] for k in engine.ids]
    assert args.repeats >= 1
    sync = torch.cuda.synchronize
    ref = serve(engine, Schedule("ar",8,"now"), args.steps, 0, width=1, sync=sync, solo=True)
    policies = PROFILES[args.profile]
    data = dict(status="running", positions=args.steps, model=meta["model_manifest_sha256"],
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
                r = serve(engine, policy, args.steps, spacing, sync=sync)
                r["rep"] = rep
                data["runs"].append(r)
                args.output.write_text(json.dumps(data,separators=(",",":")) + "\n")
                print(rep, spacing, policy.name, r["ms"], r["ticks"], r["packs"]["core"],
                      r["calls"]["head"], r["wasted"], r["first"]["p95"])
                if r["tokens"] != ref["tokens"]:
                    raise AssertionError("AR disagreement")
    data["status"] = "ok"
    args.output.write_text(json.dumps(data,separators=(",",":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--offset",type=int, default=0)
    p.add_argument("--steps",type=int, default=24)
    p.add_argument("--spacing",nargs="+",type=float,default=[0., 9.])
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--profile",choices=PROFILES, default="survey")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args)
