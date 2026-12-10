from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import MODELS
from scripts.plan_forest_mixed64 import arm_specs
from scripts.run_forest_mixed64 import configure_execution, load_executor,memory_fraction


class MixedForestExecutionTests(TestCase):
    def cell(self,model):
        return dict(model=model,target_depth=32 if model=='huginn-3.5b' else 4,
                    batch=64,workload='independent',share_prompt_kv=False,
                    arena=dict(logical_slots=100,rows=50,stored_readout_depths=(4,8,16,32)))

    def test_huginn_load_keeps_seed_and_stored_coda_banks_instead_of_readout_checkpoints(self):
        args=SimpleNamespace(assets=Path('/assets'),huginn_backend_root=Path('/backend'))
        with patch('scripts.run_forest_mixed64.verify_upstream',return_value=dict(loopspec='L',copyloop='C')), \
             patch('bench.recurrent.sglang_huginn.verify_huginn_backend',return_value='backend-sha') as verify, \
             patch('bench.recurrent.sglang_huginn.load_sglang_huginn',return_value='executor') as load:
            result=load_executor(args,dict(seed=41,context=2048),self.cell('huginn-3.5b'))
        self.assertEqual(result,('executor','backend-sha'))
        verify.assert_called_once_with(Path('/backend'),loopspec_commit='L',copyloop_commit='C')
        self.assertEqual(load.call_args.args,(Path('/assets/models')/MODELS['huginn-3.5b'],32,100,50))
        self.assertEqual(load.call_args.kwargs,dict(deterministic=True,native_packloop=True,seed=41,context=2048,
            coda_depths=(4,8,16,32),compact_kv=True,share_prompt_kv=False,mem_fraction_static=.92))
        self.assertNotIn(24,load.call_args.kwargs['coda_depths'])

    def test_both_ouro_models_use_the_same_seeded_native_loader(self):
        for model in ('ouro-1.4b','ouro-2.6b'):
            args=SimpleNamespace(assets=Path('/assets'))
            with patch('scripts.run_forest_mixed64.verify_upstream'), \
                 patch('bench.recurrent.sglang_ouro.load_sglang_ouro',return_value=model) as load:
                self.assertEqual(load_executor(args,dict(seed=41,context=2048),self.cell(model)),(model,None))
            self.assertEqual(load.call_args.args,(Path('/assets/models')/MODELS[model],4,100,50))
            self.assertEqual(load.call_args.kwargs,dict(deterministic=True,native_packloop=True,seed=41,context=2048))

    def test_explicit_memory_budget_preserves_huginn_physical_kv_geometry_and_other_execution_parameters(self):
        args=SimpleNamespace(assets=Path('/assets'),huginn_backend_root=Path('/backend'),mem_fraction_static=.94)
        cell=self.cell('huginn-3.5b')
        with patch('scripts.run_forest_mixed64.verify_upstream',return_value=dict(loopspec='L',copyloop='C')), \
             patch('bench.recurrent.sglang_huginn.verify_huginn_backend',return_value='backend-sha'), \
             patch('bench.recurrent.sglang_huginn.load_sglang_huginn',return_value='executor') as load:
            load_executor(args,dict(seed=41,context=2048),cell)
        self.assertEqual(load.call_args.args,(Path('/assets/models')/MODELS['huginn-3.5b'],32,100,50))
        self.assertEqual(load.call_args.kwargs,dict(deterministic=True,native_packloop=True,seed=41,context=2048,
            coda_depths=(4,8,16,32),compact_kv=True,share_prompt_kv=False,mem_fraction_static=.94))
        self.assertEqual(cell['arena'],dict(logical_slots=100,rows=50,stored_readout_depths=(4,8,16,32)))

    def test_memory_budget_defaults_and_invalid_values_are_explicit(self):
        self.assertEqual(memory_fraction(SimpleNamespace(),self.cell('huginn-3.5b')),.92)
        self.assertIsNone(memory_fraction(SimpleNamespace(),self.cell('ouro-1.4b')))
        for value in (0,1,-.2,float('nan'),float('inf'),True):
            with self.assertRaisesRegex(ValueError,'memory fraction'):
                memory_fraction(SimpleNamespace(mem_fraction_static=value),self.cell('huginn-3.5b'))

    def test_declared_common_modes_are_actually_enabled_and_reset_between_arms(self):
        modes=[];executor=SimpleNamespace(use_quiet_execution=modes.append)
        cell=self.cell('huginn-3.5b');specs=arm_specs('huginn-3.5b',8,'load_joint16_quiet_metadata')
        for name,spec in specs.items():
            runtime=configure_execution(executor,cell,spec)
            self.assertEqual(modes[-1],spec['bulk_execution'],name)
            self.assertEqual(runtime.quiet_window,spec['quiet_window'],name)
            self.assertEqual(runtime.atomic_cycles,spec['atomic_cycles'],name)
        configure_execution(executor,cell,specs['ar'])
        configure_execution(executor,cell,specs['loopcache1'])
        self.assertEqual(modes[-2:],['metadata',None])
        with self.assertRaisesRegex(ValueError,'Ouro'):
            configure_execution(executor,self.cell('ouro-1.4b'),specs['ar'])
