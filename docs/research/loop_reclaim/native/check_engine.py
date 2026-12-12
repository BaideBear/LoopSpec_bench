"""Cluster-only check before evaluating the decode loop."""
import json
from pathlib import Path
import sys
import torch
from document_engine import Engine
from audit import read


@torch.inference_mode()
def check(output):
    path = Path(__file__).parent / "sheet02"
    tr = read(path)
    eng = Engine(json.loads((path / "status.json").read_text()))
    eng.capture()
    assert eng.seeds == [tr[k][0]["current_input_token"] for k in eng.ids]
    ref = [tr[k][0]["target_token"] for k in eng.ids]
    def call(name, base, inputs):
        return eng.run(name, [(r, l + 1, inputs[r], base) for r,l in enumerate(eng.lengths)])
    outputs = []
    for split in (False, True):
        eng.split = split
        call("pre", 0, eng.seeds)
        for step in range(8):
            call("core", 2 + step * 16, eng.seeds)
        outputs.append(call("head", 130, eng.seeds))
    assert outputs[0] == outputs[1]
    result = dict(device=torch.cuda.get_device_name(), reference=ref, graph=outputs,
                  hf_hits=sum(p == y for p,y in zip(outputs[0],ref)), prefill_seeds_verified=True)
    print(result)
    Path(output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        check(sys.argv[1])
