"""Do not change an accepted Forest path while restoring evidence inputs."""
from copy import deepcopy
from dataclasses import fields
import subprocess,sys,types
from unittest import TestCase
from unittest.mock import patch
import bench.recurrent.forest as active_forest
from bench.common import ROOT
from bench.recurrent.benchmark import run_arm
from bench.recurrent.runtime import Request,Runtime
from scripts.probe_forest import ARMS
from test_recurrent_forest_depth_feedback import DepthOracle


class PanelCompatibilityTests(TestCase):
    def test_same_physical_ar_and_unified_forest_as_the_b4_producer(self):
        revision='b597284b510f59ee7f4548182b2041477a9c0f7d'
        for path in ('bench/recurrent/runtime.py','bench/recurrent/policies.py',
                     'bench/recurrent/sglang_huginn.py','bench/recurrent/sglang_ouro.py',
                     'bench/recurrent/loopspec.py','bench/recurrent/copyloop.py','bench/recurrent/loopcache.py'):
            self.assertEqual(subprocess.check_output(['git','-C',str(ROOT),'show',f'{revision}:{path}']),(ROOT/path).read_bytes(),path)
        def load_frozen(relative, suffix):
            name='bench.recurrent._frozen_b597284_'+suffix
            module=types.ModuleType(name);module.__package__='bench.recurrent'
            sys.modules[name]=module;self.addCleanup(sys.modules.pop,name,None)
            raw=subprocess.check_output(['git','-C',str(ROOT),'show',f'{revision}:{relative}'])
            exec(compile(raw,f'{revision}:{relative}','exec'),module.__dict__)
            return module
        old=load_frozen('bench/recurrent/benchmark.py','benchmark')
        frozen=load_frozen('bench/recurrent/forest.py','forest')
        old_fields={f.name for f in fields(frozen.ForestConfig)}
        # These later research switches must be explicitly neutral. Comparing
        # old/new entrypoints with the same imported controller is insufficient.
        neutral=dict(incumbent_compare=False,incumbent_margin=None,incumbent_min_completed=1,
                     argmax_winner=False,unit_winner_scores=False)
        for label in ('load_single16_copy8_quiet_metadata','load_single16_middle12_copy8_quiet_metadata'):
            _,options,config=ARMS[label]
            self.assertEqual({k:v for k,v in config.items() if k not in old_fields},neutral)
            old_config={k:v for k,v in config.items() if k in old_fields}
            for batch in (1,4,16):
                requests=[Request(str(i),(1+i%3,2,1),3+i%7) for i in range(batch)]
                for arm in ('ar','forest'):
                    runs=[]
                    for legacy in (True,False):
                        e=DepthOracle(batch*49);runtime=Runtime(e,batch,batch*49,quiet_window=8)
                        kwargs=(dict(loopfill=deepcopy(options),forest=deepcopy(old_config if legacy else config))
                                if arm=='forest' else {})
                        if legacy:
                            with patch.multiple(active_forest,ForestConfig=frozen.ForestConfig,
                                                ForestController=frozen.ForestController):
                                result,diagnostics=old.run_arm(runtime,requests,arm,8,target_depth=32,**kwargs)
                        else:
                            result,diagnostics=run_arm(runtime,requests,arm,8,target_depth=32,**kwargs)
                        state=diagnostics.get('forest',{})
                        runs.append((e.batches,e.commits,e.discarded,{k:r.tokens for k,r in result.requests.items()},
                            state.get('work'),state.get('suffix'),state.get('load_control')))
                    self.assertEqual(runs[0],runs[1],(label,batch,arm))
