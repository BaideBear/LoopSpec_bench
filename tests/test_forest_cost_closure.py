from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import ROOT,read_json
from bench.recurrent.forest_costs import archived_inputs,bind_costs
from bench.recurrent.matrix import CONFIG
from scripts.close_forest_cost_archive import close_archive


class CostClosureTests(TestCase):
    archive=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
    recovered=ROOT/'docs/research/global_speculation_forest/experiments/20261204-cost-dependencies/huginn-d8-b32-independent-calibration.json'
    cell=dict(model='huginn-3.5b',draft=8,workload='independent',batch=32,target_depth=32,samples=[['a']*32])

    def test_real_recovered_bytes_restore_the_exact_referenced_table_without_mutating_old_evidence(self):
        before=sha256(self.archive.read_bytes()).hexdigest();recovered=self.recovered.read_bytes()
        self.assertEqual(sha256(recovered).hexdigest(),'470ba6790b1c0870e8ea9ca870be518bd47f3d194826a5a771cf541b9198fa14')
        with self.assertRaisesRegex(ValueError,'Missing original calibration bytes'):archived_inputs(self.archive,self.cell)
        with TemporaryDirectory() as tmp:
            output=Path(tmp)/'closed.tar.gz';report=close_archive(self.archive,[self.recovered],output)
            values,provenance=archived_inputs(output,self.cell)
            self.assertEqual(values['calibration'],json.loads(recovered))
            self.assertEqual(provenance['calibration']['sha256'],sha256(recovered).hexdigest())
            self.assertTrue(provenance['calibration']['archive_member'].startswith('recovered-inputs/'))
            with tarfile.open(self.archive) as source,tarfile.open(output) as target:
                manifest=source.extractfile('manifest.json').read()
                self.assertEqual(target.extractfile('provenance/original-manifest.json').read(),manifest)
                self.assertEqual(len(json.load(target.extractfile('manifest.json'))['files']),len(json.loads(manifest)['files'])+2)
            original=deepcopy(values)
            identity=dict(values['calibration']['identity'],gpu_uuid='new-card')
            costs,transfer=bind_costs(values,identity,self.cell,{'a':(tuple(range(16)),None)},128,read_json(CONFIG))
            self.assertGreater(costs['costs']['packed']((64,)*32,3)[0],0)
            self.assertEqual(values,original);self.assertEqual(set(transfer['differing_fields']),{'gpu_uuid'})
            self.assertEqual(report['original_archive_sha256'],before)
            self.assertEqual(report['output_sha256'],sha256(output.read_bytes()).hexdigest())
        self.assertEqual(sha256(self.archive.read_bytes()).hexdigest(),before)
        self.assertEqual(self.recovered.read_bytes(),recovered)

    def test_cannot_replace_original_archive_or_use_edited_or_unrelated_costs(self):
        with self.assertRaisesRegex(ValueError,'never overwrite'):close_archive(self.archive,[self.recovered],self.archive)
        with TemporaryDirectory() as tmp:
            bad=Path(tmp)/'edited.json';data=read_json(self.recovered);data['repeats']+=1
            bad.write_text(json.dumps(data))
            for paths in ([bad],[self.recovered,self.recovered]):
                output=Path(tmp)/'rejected.tar.gz'
                with self.assertRaisesRegex(ValueError,'missing original timing reference exactly'):close_archive(self.archive,paths,output)
                self.assertFalse(output.exists())
