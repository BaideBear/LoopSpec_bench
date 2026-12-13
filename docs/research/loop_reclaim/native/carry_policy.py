"""Counterfactual resumption. No access to outputs or to later arrivals."""
from copy import deepcopy

from carry_inputs import STATES
from eot_policy import admissions as admit
from gate_policy import Gated


def trim(request,state):
    assert state in STATES and request.path and not request.outputs and not request.sent
    if state!="all":
        request.path=request.path[:1]
        if state in ("reset","fresh"):
            request.path[0].depth=0
        request.stop=False


def prepare(requests,state):
    """Use original physical private payloads in the matched controls.

    For short and fresh, live seed views are prefixes of the original
    packed position and KV vectors, or empty. No allocation or repack.
    """
    assert len(requests)==24
    saved=deepcopy(requests)
    for j in range(8,24):
        trim(requests[j],state)
    source=requests if state in ("short","fresh") else saved
    return deepcopy(source)


def admission(mode,now,active,paths,left,queue,at,cfg,*,payload):
    # Matched arms expose the original snapshot to the already-frozen
    # admission estimate. Only use metadata of requests already waiting.
    current=dict(paths)
    for j in queue:
        current[j]=payload[j]
    return admit(mode,now,active,current,left,queue,at,cfg)


class Restore(Gated):
    def __init__(self,mode,gate,payload):
        super().__init__(mode,gate)
        self.payload=payload

    def plan(self,active,paths,left,counts,done,marked):
        # blind9 gives new requests exactly four frames in one plan.
        # Keep their per-request order independent of invalidation.
        view=dict(paths)
        for j in active:
            if (j,0) not in self.owner:
                assert j>=8 and counts[j]==0 and not any((j,b) in self.owner for b in range(4))
                view[j]=self.payload[j]
        return super().plan(active,view,left,counts,done,marked)
