"""Do not change an accepted Forest path while restoring evidence inputs."""
from copy import deepcopy
import subprocess,sys,types
from unittest import TestCase
from bench.common import ROOT
from bench.recurrent.benchmark import run_arm
from bench.recurrent.runtime import Request,Runtime
from scripts.probe_forest import ARMS
from test_recurrent_forest_depth_feedback import DepthOracle


class PanelCompatibilityTests(TestCase):
    def test_same_physical_ar_and_unified_forest_as_the_b4_producer(self):
        revision='b597284b510f59ee7f4548182b2041477a9c0f7d'
        for path in ('bench/recurrent/forest.py','bench/recurrent/runtime.py','bench/recurrent/policies.py',
                     'bench/recurrent/sglang_huginn.py','bench/recurrent/sglang_ouro.py',
                     'bench/recurrent/loopspec.py','bench/recurrent/copyloop.py','bench/recurrent/loopcache.py'):
            self.assertEqual(subprocess.check_output(['git','-C',str(ROOT),'show',f'{revision}:{path}']),(ROOT/path).read_bytes(),path)
        name='bench.recurrent._frozen_b597284_benchmark';old=types.ModuleType(name);old.__package__='bench.recurrent'
        sys.modules[name]=old;self.addCleanup(sys.modules.pop,name,None)
        raw=subprocess.check_output(['git','-C',str(ROOT),'show',f'{revision}:bench/recurrent/benchmark.py'])
        exec(compile(raw,f'{revision}:benchmark.py','exec'),old.__dict__)
        _,options,config=ARMS['load_single16_copy8_quiet_metadata']
        for batch in (1,4,16):
            requests=[Request(str(i),(1+i%3,2,1),3+i%7) for i in range(batch)]
            for arm in ('ar','forest'):
                runs=[]
                for invoke in (old.run_arm,run_arm):
                    e=DepthOracle(batch*49);runtime=Runtime(e,batch,batch*49,quiet_window=8)
                    result,diagnostics=invoke(runtime,requests,arm,8,target_depth=32,
                        **(dict(loopfill=deepcopy(options),forest=deepcopy(config)) if arm=='forest' else {}))
                    forest=diagnostics.get('forest',{})
                    runs.append((e.batches,e.commits,e.discarded,{k:r.tokens for k,r in result.requests.items()},
                        forest.get('work'),forest.get('suffix'),forest.get('load_control')))
                self.assertEqual(runs[0],runs[1],(batch,arm))
