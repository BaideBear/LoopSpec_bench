"""Check that a single altered event still fails in every policy."""
from pathlib import Path
import json
import sys

import lease_policy
from audit_pool import run
from test_pool_log import cases,change


def test(d):
    count=0
    for r in d["runs"]:
        run(d,r,lease_policy)
        for v,key,replacement in cases(r):
            with change(v,key,replacement):
                try:
                    run(d,r,lease_policy)
                except AssertionError:
                    count+=1
                else:
                    raise ValueError((r["arm"],count,key,replacement))
    return count


if __name__=="__main__":
    print("Rejected edited records",test(json.loads(Path(sys.argv[1]).read_text())))
