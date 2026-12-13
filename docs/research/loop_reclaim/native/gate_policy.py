"""Eligibility only. No changes to the graph, admissions, lifetime or page order."""
import random
from eot_policy import Cache

GATES=("full","root","prefix")
MODES=("kv","exp","delta")
SUBSETS={"late":("exp","exp","delta","delta"),
         "early":("delta","delta","exp","exp")}
BATCHES={103:(160,97,8),104:(161,105,8)}


def config(n,rep):
    assert n in BATCHES and rep in (0,1)
    seed=BATCHES[n][0]
    warm=[0,1,2,3]*6
    random.Random(seed*113+989).shuffle(warm)
    # Each three-arm block has all three gates and all three formats.
    # The two secondary depth controls are only used with a runnable prefix.
    cells=[(MODES[i],GATES[(i+j+n-103)%3]) for j in range(3) for i in range(3)]
    cells.insert(3,("late","prefix"))
    cells.insert(7,("early","prefix"))
    if n==104:
        cells=cells[4:]+cells[:4]
    keys=[f"{mode}.{gate}.{(0,20)[(i+r)%2]}"
          for r in (0,1) for i,(mode,gate) in enumerate(cells)]
    assert len(set(keys))==22
    return dict(n=24,initial=8,seed=seed,max_tokens=32,length=1024,warm=warm,
                tick_ms=40.,guard_ms=1250,arms=keys[::1-2*rep],repeats=1,horizon_ms=1050,
                cap=8,backed=True,order=rep)


class Gated(Cache):
    def __init__(self,mode,gate):
        assert mode=="blind9" and gate in GATES
        super().__init__(mode)
        self.gate=gate

    def allocate(self,active,paths,masks):
        # Filter availability BEFORE the 32-row fair allocation so that
        # a blocked successor cannot take a row away from a different user.
        ready={}
        for j in active:
            m=masks[j]
            if m!=15:
                if self.gate=="full":
                    m=0
                elif self.gate=="root":
                    m&=1<<paths[j][0]
            ready[j]=m
        return super().allocate(active,paths,ready)
