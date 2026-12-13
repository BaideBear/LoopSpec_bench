"""Run only through run.sh on an idle n33 GPU. Save sampled BF16 words on n33."""
from pathlib import Path
import sys
import json

import numpy as np
import torch

from bench.huginn_state import state_bank
from document_engine import load_model
from eot_inputs import HERE,model,digest,inputs
from folded_bench import frozen


@torch.inference_mode()
def capture(path):
    assert not path.exists()
    path.mkdir()
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    manifest=json.loads((model()/"benchmark_manifest.json").read_text())
    assert manifest["manifest_sha256"]==meta["model_manifest_sha256"] and manifest["weights_verified"]
    m=load_model(model())
    bank=state_bank(2048,5280,m.config.init_values["std"],m.emb_scale,meta["seed"],"cuda",m.dtype)
    batch,_=inputs(96)
    files=["rank_sample.py","document_engine.py","folded_bench.py","eot_inputs.py"]
    data=dict(model=manifest["manifest_sha256"],source={k:digest(HERE/k) for k in files},
              device=torch.cuda.get_device_name(),torch=torch.__version__,batch=96,rows=[])
    for j in range(3):
        history,cache=frozen(m,bank[:,:1024],batch.docs[j])
        # Two 8-token windows per history. Equal axes for the adjacent-token
        # and the adjacent-recurrence controls. One packet spans one block.
        windows=[128+64*j,1000-64*j]
        for kind in ("input","key","value"):
            samples=[]
            for block in range(4):
                planes=[]
                for t in range(32):
                    if kind=="input":
                        x=history[block][t]
                    else:
                        table=cache.key_cache if kind=="key" else cache.value_cache
                        x=table[2+4*t+block][0].transpose(0,1)
                    assert x.shape[0]==1024 and x.dtype==torch.bfloat16
                    planes.append(torch.stack([x[a:a+8].reshape(8,5280) for a in windows]))
                samples.append(torch.stack(planes))
            tensor=torch.stack(samples).contiguous()
            assert tensor.shape==(4,32,2,8,5280) and torch.isfinite(tensor).all()
            file=path/f"{j}_{kind}.npy"
            arr=tensor.view(torch.int16).cpu().numpy().view(np.uint16)
            np.save(file,arr,allow_pickle=False)
            data["rows"].append(dict(id=batch.ids[j],fp=batch.fingerprints()[j],windows=windows,
                                     kind=kind,file=file.name,shape=list(arr.shape)))
        del history,cache,samples,planes,tensor,x,arr,table
        print("sampled",j,batch.ids[j])
    data["status"]="ok"
    (path/"capture.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    capture(Path(sys.argv[1]))
