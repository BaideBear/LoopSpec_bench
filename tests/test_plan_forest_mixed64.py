from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import MODELS, ROOT, digest, read_json, write_json
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.freeze_shared_a800_mixed64 import freeze
from scripts.plan_forest_mixed64 import arm_specs, build_plan


class ForestMixedPlanTests(TestCase):
    candidates = {'ouro-1.4b':'load_joint16_ouro','ouro-2.6b':'load_joint16_ouro',
                  'huginn-3.5b':'load_joint16_quiet_metadata'}

    def fixtures(self,root):
        config=deepcopy(read_json(CONFIG))
        def rows(count):
            return [dict(id=f'{dataset}:{i}',dataset=dataset,index=i,
                input_ids_by_model={m:[d+1,i+3,j+10] for j,m in enumerate(MODELS)},
                input_sha256_by_model={m:digest([d+1,i+3,j+10]) for j,m in enumerate(MODELS)})
                for d,dataset in enumerate(config['datasets']) for i in range(count)]
        write_json(root/'historical.json',dict(records=rows(5)))
        write_json(root/'cohort.json',dict(records=rows(128)))
        config['canonical']=dict(path='historical.json',sha256=sha256_file(root/'historical.json'))
        config['independent_cohort_sha256']=sha256_file(root/'cohort.json')
        for model,name in MODELS.items():
            write_json(root/'models'/name/'benchmark_manifest.json',dict(weights_verified=True,manifest_sha256=digest(model)))
        frozen=freeze(config,root,root/'cohort.json');write_json(root/'frozen.json',frozen)
        return config,(root/'frozen.json',sha256_file(root/'frozen.json'))

    def test_full_plan_keeps_every_frozen_group_and_both_draft_labels(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root=Path(tmp);config,frozen=self.fixtures(root)
            plan=build_plan(root,root/'cohort.json',frozen,self.candidates,config=config)
            self.assertEqual((plan['total_cells'],plan['total_batch_groups']),(84,768))
            self.assertFalse(plan['execution_ready'])
            source=read_json(frozen[0])
            for c in plan['cells']:
                expected=source['models'][c['model']][c['workload']][str(c['batch'])]
                self.assertEqual([list(s) for s in c['samples']],[r['samples'] for r in expected])
                self.assertEqual(c['input_sha256'],[r['input_sha256'] for r in expected])
                self.assertEqual(set(c['arms']),{'ar','forest',*config['speculative_methods']})
                self.assertGreaterEqual(c['arena']['rows'],c['batch'])
                if c['model']=='huginn-3.5b':
                    # Forest's shared coda must not allocate separate R24
                    # histories merely because it requests R24 logits.
                    self.assertNotIn(24,c['arena']['stored_readout_depths'])
                    self.assertIn(24,c['arena']['actual_readout_depths']['forest'])
                    self.assertGreater(c['arena']['kv_bytes'],0)
                self.assertEqual(c['arms']['loopfill']['loopfill']['nodes'],16)
            self.assertEqual(plan['timed_executions_per_arm_per_slot'],1)
            # Rehashed tampering is still rejected by frozen_slots' case/order
            # checks, rather than accepted as a new performance workload.
            source['models']['huginn-3.5b']['historical']['1'].reverse()
            write_json(root/'tampered.json',source)
            with self.assertRaisesRegex(ValueError,'case ID, order'):
                build_plan(root,root/'cohort.json',(root/'tampered.json',sha256_file(root/'tampered.json')),
                           self.candidates,config=config)

    def test_common_optimization_is_shared_and_unsupported_modes_are_not_claimed(self):
        specs=arm_specs('huginn-3.5b',8,self.candidates['huginn-3.5b'])
        for arm in ('ar','wavefront','loopfill','forest'):
            self.assertEqual((specs[arm]['quiet_window'],specs[arm]['bulk_execution']),(8,'metadata'))
        for arm in ('loopspec','loopspec_dual','copyloop'):
            self.assertTrue(specs[arm]['atomic_cycles'])
            self.assertEqual(specs[arm]['bulk_execution'],'metadata')
        for arm in ('loopcache1','loopcache2','loopcache3','packloop'):
            self.assertIsNone(specs[arm]['bulk_execution'])
            self.assertFalse(specs[arm]['atomic_cycles'])
            self.assertEqual(specs[arm]['quiet_window'],1)
        ouro=arm_specs('ouro-1.4b',2,self.candidates['ouro-1.4b'])
        self.assertTrue(all(v['bulk_execution'] is None for v in ouro.values()))
        with self.assertRaises(ValueError):arm_specs('ouro-1.4b',1,'load_joint16_quiet_metadata')
        with self.assertRaises(ValueError):arm_specs('huginn-3.5b',16,self.candidates['huginn-3.5b'])
        with self.assertRaises(ValueError):arm_specs('huginn-3.5b',8,'ar_quiet_metadata')

    def test_conditional_candidate_preserves_every_baseline_and_its_tree_budget(self):
        old=arm_specs('ouro-1.4b',1,'load_joint16_ouro')
        new=arm_specs('ouro-1.4b',1,'load_joint16_conditional08_ouro')
        self.assertEqual({k:v for k,v in old.items() if k!='forest'},
                         {k:v for k,v in new.items() if k!='forest'})
        expected=deepcopy(old['forest'])
        expected['alias']='load_joint16_conditional08_ouro'
        expected['config']['skip_feedback_confidence']=.8
        self.assertEqual(new['forest'],expected)
