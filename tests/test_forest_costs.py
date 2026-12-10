from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from bench.common import ROOT, read_json
from bench.recurrent.forest_costs import archived_inputs, bind_costs
from bench.recurrent.matrix import CONFIG


class ForestCostTests(TestCase):
    archive = ROOT / 'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'

    def test_h800_transfer_is_explicit_model_and_architecture_scoped_and_preserves_costs(self):
        from bench.common import digest
        cell = dict(model='huginn-3.5b', draft=8, workload='historical', batch=8,
                    target_depth=32, samples=[['a']*8])
        values, _ = archived_inputs(self.archive, cell)
        before = digest(values)
        source = values['calibration']['identity']
        self.assertEqual((source['gpu'], source['capability']), ('NVIDIA A800-SXM4-80GB', [8, 0]))
        identity = dict(source, gpu='NVIDIA H800 PCIe', capability=[9, 0], gpu_uuid='H800-uuid')
        kwargs = dict(values=values, identity=identity, cell=cell,
                      records={'a': ((1,)*16, None)}, tokens=128, matrix=read_json(CONFIG))
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            bind_costs(**kwargs)
        _, transfer = bind_costs(**kwargs, allow_h800_transfer=True)
        self.assertTrue(transfer['explicit_h800_hardware_transfer'])
        self.assertTrue(transfer['scheduling_costs_approximate'])
        self.assertEqual(transfer['differing_fields']['gpu']['source'], source['gpu'])
        self.assertEqual(digest(values), before)
        for changed in (dict(identity=dict(identity, dtype='wrong')),
                        dict(identity=dict(identity, capability=[10, 0])),
                        dict(cell=dict(cell, model='ouro-1.4b'))):
            with self.assertRaises(ValueError):
                bind_costs(**dict(kwargs, **changed), allow_h800_transfer=True)

    def test_real_archived_ouro_inputs_support_all_seven_batch_tiers(self):
        matrix = read_json(CONFIG)
        for draft in (1, 2):
            for batch in (1, 2, 4, 8, 16, 32, 64):
                cell = dict(model='ouro-1.4b', draft=draft, workload='historical', batch=batch,
                            target_depth=4, samples=[['a']*batch])
                values, provenance = archived_inputs(self.archive, cell)
                source = deepcopy(values)
                identity = dict(values['calibration']['identity'], gpu_uuid='new-gpu', native_packloop_sha256='new-source')
                costs, transfer = bind_costs(values, identity, cell, {'a': (tuple(range(16)), None)}, 128, matrix)
                self.assertTrue(transfer['scheduling_costs_approximate'])
                self.assertEqual(set(transfer['differing_fields']), {'gpu_uuid', 'native_packloop_sha256'})
                self.assertEqual(values, source)
                self.assertGreater(costs['costs']['packed']((64,)*batch, 3)[0], 0)
                self.assertEqual(len(provenance['calibration']['sha256']), 64)

    def test_rejects_unmatched_dtype_model_and_context(self):
        cell = dict(model='ouro-1.4b', draft=1, workload='historical', batch=1, target_depth=4, samples=[['a']])
        values, _ = archived_inputs(self.archive, cell)
        identity = values['calibration']['identity']
        for field, wrong in (('dtype', 'torch.bfloat16'), ('model', 'ouro-2.6b'), ('torch', 'different')):
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                bind_costs(values, dict(identity, **{field: wrong}), cell, {'a': ((1,)*16, None)}, 128, read_json(CONFIG))
        with self.assertRaises(ValueError):
            bind_costs(values, identity, cell, {'a': ((1,)*2048, None)}, 128, read_json(CONFIG))

    def test_ragged_b64_reuses_source_geometry_and_discloses_transfer_without_mutation(self):
        from unittest.mock import patch
        from test_packloop_ragged import RaggedPackloopCostsTests
        from bench.common import digest
        from bench.recurrent.runtime import Request
        artifact,args=RaggedPackloopCostsTests().binding('historical')
        values=dict(calibration=artifact,width={'source':'existing-width'})
        identity=dict(args['identity'],gpu_uuid='new-card',native_packloop_sha256='new-source')
        cell=dict(model='huginn-3.5b',draft=8,target_depth=32,batch=64,workload='historical',
                  samples=args['slots'],share_prompt_kv=True)
        before=digest(values)
        with patch('bench.recurrent.forest_costs.verify_width_artifact',return_value=3) as width:
            pack,transfer=bind_costs(values,identity,cell,args['records'],5,{},plan_sha='mixed64')
            width.assert_called_once_with(values['width'],args['identity'],64,{})
            with self.assertRaises(ValueError):
                bind_costs(values,identity,cell,args['records'],5,{},plan_sha='different-plan')
            with self.assertRaisesRegex(ValueError,'incompatible'):
                bind_costs(values,dict(identity,dtype='different'),cell,args['records'],5,{},plan_sha='mixed64')
        self.assertEqual(digest(values),before)
        self.assertTrue(transfer['scheduling_costs_approximate'])
        self.assertEqual(set(transfer['differing_fields']),{'gpu_uuid','native_packloop_sha256'})
        self.assertEqual(transfer['ragged_costs']['estimated_points'],0)
        requests=[Request(str(i),args['records']['short'][0],5) for i in range(64)]
        self.assertGreater(pack['costs']['packed'].for_requests(requests)((7,)*64,3)[0],0)

    def test_explicit_b32_borrowing_uses_the_b64_surface_without_extrapolating_batch_counts(self):
        from unittest.mock import patch
        from test_packloop_ragged import RaggedPackloopCostsTests
        from bench.common import digest
        from bench.recurrent.forest_costs import borrowed_ragged_geometry,comparison_inputs
        from bench.recurrent.runtime import Request
        artifact,args=RaggedPackloopCostsTests().binding('historical')
        source=dict(model='huginn-3.5b',draft=8,target_depth=32,batch=64,workload='historical',
                    samples=args['slots'],share_prompt_kv=True)
        target=dict(source,batch=32,samples=[tuple([case[0]]*32) for case in source['samples']])
        original=dict(calibration=artifact,width={'source':'existing-width'})
        original_hash=digest(original)
        missing='Missing original calibration bytes: '+'c'*64
        with patch('bench.recurrent.forest_costs.archived_inputs',side_effect=[ValueError(missing),(original,{'source':'B64'})]) as read:
            values,provenance=comparison_inputs('archive',target,source_cell=source)
            self.assertEqual(read.call_args_list[0].args,('archive',target))
            self.assertEqual(read.call_args_list[1].args,('archive',source))
        self.assertEqual(provenance['unavailable_original_calibration_sha256'],'c'*64)
        identity=artifact['identity']
        before=digest(values)
        with patch('bench.recurrent.forest_costs.verify_width_artifact',return_value=3):
            pack,transfer=bind_costs(values,identity,target,args['records'],5,{},plan_sha='mixed64')
            with self.assertRaises(ValueError):bind_costs(values,identity,target,args['records'],6,{},plan_sha='mixed64')
        self.assertEqual(digest(original),original_hash);self.assertEqual(digest(values),before)
        self.assertTrue(transfer['scheduling_costs_approximate'])
        self.assertEqual(transfer['differing_fields'],{})
        self.assertEqual(transfer['borrowed_ragged_geometry']['requested_batch'],32)
        self.assertEqual(transfer['borrowed_ragged_geometry']['source_batch'],64)
        for key in ('short','long'):
            requests=[Request(str(i),args['records'][key][0],5) for i in range(32)]
            for n in (1,16,32):
                contexts=tuple(len(r.prompt)+i%5 for i,r in enumerate(requests[:n]))
                self.assertGreater(pack['costs']['packed'].for_requests(requests)(contexts,3)[0],0)
        for changes in (dict(batch=16),dict(workload='independent'),dict(draft=4),
                        dict(samples=list(reversed(target['samples']))),dict(share_prompt_kv=False)):
            with self.assertRaisesRegex(ValueError,'Borrowed ragged'):
                borrowed_ragged_geometry(dict(target,**changes),source)

    def test_b32_cost_borrowing_never_hides_a_corrupt_or_missing_width_input(self):
        from unittest.mock import patch
        from bench.recurrent.forest_costs import comparison_inputs
        source=dict(model='huginn-3.5b',draft=8,target_depth=32,batch=64,workload='historical',
                    samples=[('a',)*64],share_prompt_kv=True)
        target=dict(source,batch=32,samples=[('a',)*32])
        for message in ('Archived PackLoop dependency checksum mismatch','Missing original width bytes: '+'c'*64):
            with patch('bench.recurrent.forest_costs.archived_inputs',side_effect=ValueError(message)) as read:
                with self.assertRaisesRegex(ValueError,message):comparison_inputs('archive',target,source_cell=source)
                self.assertEqual(read.call_count,1)
        with patch('bench.recurrent.forest_costs.archived_inputs',return_value=('original','provenance')) as read:
            self.assertEqual(comparison_inputs('archive',target,source_cell=source),('original','provenance'))
            self.assertEqual(read.call_count,1)
