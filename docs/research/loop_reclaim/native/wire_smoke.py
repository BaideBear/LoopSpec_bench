"""n33-only GPU contract check on synthetic words. Exports tiny samples for a separate CPU process."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
import torch
from wire_api import Wire,KV_SHAPE,X_SHAPE
from eot_inputs import HERE,digest


def test(target,folder):
    assert not target.exists()
    folder.mkdir()
    torch.manual_seed(131)
    work=Wire()
    rows=[]
    for kv in (False,True):
        shape=KV_SHAPE if kv else X_SHAPE
        raw=torch.randint(-32768,32768,shape,dtype=torch.int16,device="cuda")
        # Leave one block random and create repeated or slowly changing
        # blocks, including sign wraparound and a constant final block.
        y=raw.view(-1,8,4,1024,5280)
        for t in range(8):
            y[:,t,1].copy_(y[:,0,1]+t)
            y[:,t,2].copy_(y[:,0,2]+t*237)
            y[:,t,3].zero_()
        x=raw.view(torch.bfloat16)
        for delta in (False,True):
            work.encode(x,kv,delta)
            edges,starts,h=work.layout(kv)
            dst=torch.empty_like(x).fill_(float("nan"))
            step=len(starts)//32
            for chunk in reversed(range(32)):
                work.decode(dst,kv,chunk*step,step)
            bad=torch.count_nonzero(dst.view(torch.int16)!=raw).item()
            assert not bad,bad
            tag=f"{int(kv)}{int(delta)}"
            packets=[]
            for i in range(4):
                p=len(starts)//4*i+int(kv)
                a=starts[p]
                blob=work.buffer[a:starts[p+1]].cpu().numpy().tobytes()
                if kv:
                    v=raw[1,i::4,:,:8,:].transpose(1,2).contiguous().reshape(8,8,5280)
                else:
                    v=raw[i::4,:8]
                np.save(folder/f"{tag}_{i}.npy",v.cpu().numpy().view(np.uint16),allow_pickle=False)
                packets.append(dict(packet=p,sha256=sha256(blob).hexdigest(),size=len(blob)))
            rows.append(dict(kv=kv,delta=delta,bad=bad,total=edges[-1],
                             modes=int(((h[:,0]>>8)&255==3).sum()),packets=packets))
            print(kv,delta,rows[-1]["total"],rows[-1]["modes"])
    files={f:digest(HERE/f) for f in ("wire.cu","wire_build.sh","wire_smoke.py","wire_api.py")}
    target.write_text(json.dumps(dict(rows=rows,sources=files,status="ok"),indent=2)+"\n")


if __name__=="__main__":
    test(Path(sys.argv[1]),Path(sys.argv[2]))
