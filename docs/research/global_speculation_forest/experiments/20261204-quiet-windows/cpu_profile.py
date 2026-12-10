"""Local synthetic profiling only: not an A800 speed or correctness receipt."""
import cProfile
import json
from pathlib import Path
import platform
import pstats

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from bench.recurrent.wavefront import WaveFront
from test_recurrent_forest import prediction
from test_recurrent_runtime import OracleExecutor

profiles={}
for method in ('ar','wavefront','forest'):
    expected=None
    for window in (1,8):
        requests=[Request(str(i),(i%16+1,2,3),128) for i in range(64)]
        c=ForestController(32,(8,16),config=ForestConfig(4,prune_nodes=3,fast_prepare=True,
            fast_plan=True,share_readout_cache=True,event_accounting=True),loopfill=dict(suffix_budget=0))
        make={'ar':lambda r:GreedyPipeline(r,32),'wavefront':lambda r:WaveFront(r,32,8),
              'forest':c.make_policy}[method]
        p=cProfile.Profile();p.enable()
        result=Runtime(OracleExecutor(prediction),64,256,quiet_window=window).run(requests,make,
                   batch_policy=c if method=='forest' else None)
        p.disable()
        signature=({k:(v.tokens,v.loop_steps,v.loop_rows) for k,v in result.requests.items()},result.forwards)
        if expected is not None:assert signature==expected
        expected=signature
        stats=pstats.Stats(p)
        selected={}
        for (file,_,function),(primitive,calls,self_time,inclusive,_) in stats.stats.items():
            if (Path(file).name in ('runtime.py','forest.py','quiet.py','policies.py','wavefront.py')
                    and function in ('run','plan','prepare','step','step_quiet','quiet_horizon','validate_quiet','account_quiet')
                    or Path(file).name=='dataclasses.py' and function=='replace'):
                selected[Path(file).name+':'+function]=dict(calls=calls,self_seconds=self_time,
                                                          inclusive_seconds=inclusive)
        profiles[method+':'+str(window)]=dict(total_calls=stats.total_calls,total_profiled_seconds=stats.total_tt,
            actual_core_calls=result.forwards,scheduler_steps=result.scheduler_steps,
            skipped_scheduler_rounds=result.coalesced_forwards,functions=selected)
out=dict(scope='Local CPU synthetic diagnostic; not GPU timing or mixed64',host=platform.platform(),
    python=platform.python_version(),inputs=dict(batch=64,tokens=128,depth=32,drafts=[8,16],
    prompt='(request_index % 16 + 1, 2, 3)',prediction='tests.test_recurrent_forest.prediction'),profiles=profiles)
Path(__file__).with_name('cpu-profile.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in profiles.items():print(k,v['total_calls'],v['scheduler_steps'],v['skipped_scheduler_rounds'])
