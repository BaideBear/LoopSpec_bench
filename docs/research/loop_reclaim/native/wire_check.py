"""Independent CPU byte checks in the n33 environment."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

from rank_codec import encode,generic,decode
from eot_inputs import HERE,digest


def check(root,folder):
    d=json.loads((root/"wire_smoke.json").read_text())
    assert d["status"]=="ok"
    assert all(digest(HERE/k)==v for k,v in d["sources"].items())
    for i,r in enumerate(d["rows"]):
        kv,delta=divmod(i,2)
        assert r["kv"]==kv and r["delta"]==delta and not r["bad"]
        assert r["modes"]==delta*(kv+1)*512
        assert len(r["packets"])==4
        for j,packet in enumerate(r["packets"]):
            x=np.load(folder/f"{kv}{delta}_{j}.npy",allow_pickle=False)
            blob=generic(x)
            if delta:
                blob=min((blob,encode(x,"loop")),key=len)
            assert len(blob)==packet["size"] and sha256(blob).hexdigest()==packet["sha256"]
            assert np.array_equal(decode(blob),x)
    assert len(d["rows"])==4
    print("Matched all 16 CPU and GPU packet digests.")


if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
