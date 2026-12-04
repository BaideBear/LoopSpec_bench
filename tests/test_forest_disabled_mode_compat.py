"""Preserve physical behavior when extending the already measured frozen panel."""
from dataclasses import fields
import subprocess,sys,types
from unittest import TestCase
from bench.common import ROOT
from bench.recurrent.forest import ForestConfig,ForestController
from bench.recurrent.runtime import Request,Runtime
from scripts.probe_forest import ARMS
from test_recurrent_forest_depth_feedback import DepthOracle


class DisabledModeCompatibilityTests(TestCase):
    def test_disabled_competition_matches_the_actual_frozen_producer_at_every_physical_lane(self):
        revision='05a08f18cae92fe10cd50ea9d2e1e67fc849ce96'
        for path in ('bench/recurrent/runtime.py','bench/recurrent/policies.py',
                     'bench/recurrent/sglang_ouro.py','bench/recurrent/sglang_huginn.py'):
            raw=subprocess.check_output(['git','-C',str(ROOT),'show',f'{revision}:{path}'])
            self.assertEqual(raw,(ROOT/path).read_bytes(),path)
        source=subprocess.check_output(['git','-C',str(ROOT),'show',f'{revision}:bench/recurrent/forest.py'])
        name='bench.recurrent._frozen_05a08f1_forest';old=types.ModuleType(name)
        old.__package__='bench.recurrent';sys.modules[name]=old
        self.addCleanup(sys.modules.pop,name,None)
        exec(compile(source,f'{revision}:bench/recurrent/forest.py','exec'),old.__dict__)
        old_fields={f.name for f in fields(old.ForestConfig)}
        self.assertEqual({f.name for f in fields(ForestConfig)}-old_fields,
                         {'pause_competition_margin', 'incumbent_compare', 'incumbent_margin', 'incumbent_min_completed',
                          'argmax_winner', 'unit_winner_scores'})
        for label in ('load_joint16_ouro','load_joint16_conditional08_ouro','load_joint16_pausezero_ouro',
                      'load_joint16_quiet_metadata'):
            _,options,cfg=ARMS[label];depth=4 if label.endswith('_ouro') else 32
            checkpoints=(1,2) if depth==4 else (4,8)
            self.assertIsNone(cfg['pause_competition_margin'])
            self.assertFalse(cfg['incumbent_compare'])
            self.assertIsNone(cfg['incumbent_margin'])
            self.assertEqual(cfg['incumbent_min_completed'], 1)
            self.assertFalse(cfg['argmax_winner'] or cfg['unit_winner_scores'])
            for batch in (1,3,32):
                requests=[Request(str(i),(1+i%3,2,1),9) for i in range(batch)]
                snapshots=[]
                for config_type,controller_type in ((old.ForestConfig,old.ForestController),(ForestConfig,ForestController)):
                    accepted={f.name for f in fields(config_type)}
                    config=config_type(**{k:v for k,v in cfg.items() if k in accepted})
                    c=controller_type(depth,checkpoints,config=config,loopfill=options,batch_capacity=batch)
                    e=DepthOracle(batch*49)
                    result=Runtime(e,batch,batch*49,quiet_window=8 if depth==32 else 1).run(requests,c.make_policy,batch_policy=c)
                    d=c.diagnostics()
                    snapshots.append((e.batches,e.commits,e.discarded,{k:r.tokens for k,r in result.requests.items()},
                                      d['work'],d['pruning']['trace'],d.get('zero_pause'),d['readout_gates']))
                self.assertEqual(snapshots[0],snapshots[1],(label,batch))
