"""Interleaved GPU runs against full-depth autoregression on the same backend."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import torch
import triton
from audit import read
from document_engine import Engine
from document_service import decode

HERE = Path(__file__).parent


@torch.inference_mode()
def run(args):
    sheet = HERE / "sheet02"
    traces = read(sheet)
    meta = json.loads((sheet/"status.json").read_text())
    assert 1 < args.positions <= meta["positions"] and args.repeats >= 1
    engine = Engine(meta)
    engine.capture()
    assert engine.seeds == [traces[k][0]["current_input_token"] for k in engine.ids]
    hf = [[r["target_token"] for r in traces[k][:args.positions]] for k in engine.ids]
    baseline = decode(engine, "ar", args.positions, solo=True, sync=torch.cuda.synchronize)
    ref = baseline["tokens"]
    result = dict(status="running", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  triton=triton.__version__, python=platform.python_version(), positions=args.positions,
                  sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in list(HERE.glob("document_*.py")) + [Path(__file__)]},
                  samples=engine.ids, prefill_seeds=engine.seeds, sheet=meta["shared_prefix_sha256"],
                  model=meta["model_manifest_sha256"], ar_solo=baseline,
                  hf_common_prefix=[next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v), len(a))
                                    for a,b in zip(hf,ref)], runs=[])
    def save():
        args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    save()
    arms = [("ar", 4, False), ("fixed", 4, False), ("group", 4, False),
            ("wait", 4, False), ("wait", 4, True), ("fixed", 4, True)]
    for rep in range(args.repeats):
        for spacing in (args.spacing if rep % 2 == 0 else args.spacing[::-1]):
            for mode, interval, solo in (arms if rep % 2 == 0 else arms[::-1]):
                r = decode(engine, mode, args.positions, spacing, interval, solo,
                           sync=torch.cuda.synchronize)
                r["rep"] = rep
                r["matches"] = sum(u == v for a,b in zip(r["tokens"], ref, strict=True)
                                   for u,v in zip(a,b, strict=True))
                result["runs"].append(r)
                save()
                print(rep, spacing, mode, solo, r["matches"], r["ms"], r["ticks"], r["packs"]["core"])
                if r["tokens"] != ref:
                    raise AssertionError("mismatch vs backend AR")
    result["status"] = "ok"
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--positions", type=int, default=24)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--spacing", type=float, nargs="+", default=[0., 9.])
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
