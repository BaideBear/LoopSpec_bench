"""Reuse only a containing original domain; preserve the requested width choice."""
from copy import deepcopy
from pathlib import Path
import json
import tarfile
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, decode_json_bytes, digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_costs import archived_inputs, bind_costs, borrowed_ragged_geometry, comparison_inputs
from bench.recurrent.matrix import CONFIG
from bench.recurrent.packloop_ragged import load_ragged_costs
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from test_packloop_ragged import RaggedPackloopCostsTests


class IndependentBorrowTests(TestCase):
    def fixture(self):
        artifact, args = RaggedPackloopCostsTests().binding('independent')
        source = dict(model='huginn-3.5b', draft=8, target_depth=32, batch=64,
            workload='independent', share_prompt_kv=False, samples=args['slots'])
        group = source['samples'][0]
        target = dict(source, batch=32, samples=[group[:32], group[32:], group[::2]])
        return artifact, args, source, target

    def test_all_live_counts_and_progress_fit_without_changing_source_values(self):
        artifact, args, source, target = self.fixture()
        values = dict(calibration=artifact, width={'existing-width': True}, ragged_source_cell=source)
        before = deepcopy(values)
        geometry = borrowed_ragged_geometry(target, source, records=args['records'], tokens=5)
        self.assertEqual(geometry['containment']['live_count_domains'], 96)
        with patch('bench.recurrent.forest_costs.verify_width_artifact', return_value=8):
            pack, transfer = bind_costs(values, artifact['identity'], target, args['records'], 5, {}, plan_sha='mixed64')
        self.assertEqual(values, before)
        self.assertTrue(transfer['scheduling_costs_approximate'])
        self.assertEqual(transfer['borrowed_ragged_geometry'], geometry)
        for group in target['samples']:
            requests = [Request(str(i), args['records'][key][0], 5) for i, key in enumerate(group)]
            for n in range(1, 33):
                contexts = tuple(len(r.prompt)+i%5 for i,r in enumerate(requests[:n]))
                for costs in pack['costs'].values():
                    for width in (3, 8):
                        self.assertGreater(min(costs.for_requests(requests)(contexts, width)), 0)

    def test_a_fitting_full_start_is_not_enough_for_subsets_or_future_decode(self):
        artifact, args, source, target = self.fixture()
        short = [k for k,v in args['records'].items() if len(v[0])==7]
        long = [k for k,v in args['records'].items() if len(v[0])==10]
        additional = {f'extra-{i}': ((1,)*7, None) for i in range(8)}
        cases = [(dict(args['records'], extra=((1,)*14, None)), ('extra', *source['samples'][0][1:32])),
                 (dict(args['records'], **additional), tuple(short)+tuple(additional)+tuple(long[:8]))]
        for records, group in cases:
            changed = dict(target, samples=[group])
            costs = load_ragged_costs(artifact, **dict(args, records=records))
            requests = [Request(str(i), records[k][0], 5) for i,k in enumerate(group)]
            # Its complete initial batch is covered, but a surviving subset or
            # the remaining output budget can leave the measured domain.
            self.assertGreater(costs['packed'].for_requests(requests)(tuple(len(r.prompt) for r in requests), 3)[0], 0)
            with self.assertRaisesRegex(ValueError, 'exceeds the B64 envelope'):
                borrowed_ragged_geometry(changed, source, records=records, tokens=5)

    def test_wrong_inputs_budget_and_sharing_are_rejected_before_binding(self):
        _, args, source, target = self.fixture()
        for records, tokens in ((None, 5), (args['records'], None), ({}, 5), (args['records'], True)):
            with self.assertRaises(ValueError):
                borrowed_ragged_geometry(target, source, records=records, tokens=tokens)
        for changes in (dict(batch=16), dict(draft=4), dict(share_prompt_kv=True), dict(model='ouro-1.4b')):
            with self.assertRaises(ValueError):
                borrowed_ragged_geometry(dict(target, **changes), source, records=args['records'], tokens=5)

    def test_missing_attention_table_does_not_replace_the_requested_width(self):
        artifact, args, source, target = self.fixture()
        original = dict(calibration=artifact, width={'B64-width': True})
        requested_width = {'B32-width': True}
        reference = dict(original_receipt_sha256='a'*64, width=dict(sha256='b'*64, archive_member='original-width.json'))
        before = deepcopy(original)
        with patch('bench.recurrent.forest_costs.archived_inputs', side_effect=[
                ValueError('Missing original calibration bytes: '+'c'*64), (original, {'original_receipt_sha256':'d'*64})]), \
             patch('bench.recurrent.forest_costs._requested_width', return_value=(requested_width, reference)):
            values, provenance = comparison_inputs('archive', target, source_cell=source, records=args['records'], tokens=5)
        self.assertEqual(values['width'], requested_width)
        self.assertEqual(values['calibration'], artifact)
        self.assertEqual(original, before)
        self.assertEqual(provenance['requested_original_receipt_sha256'], 'a'*64)
        self.assertEqual(provenance['width'], reference['width'])
        self.assertEqual(provenance['unavailable_original_calibration_sha256'], 'c'*64)

    def test_partial_source_or_missing_requested_width_is_not_hidden(self):
        artifact, args, source, target = self.fixture()
        missing = ValueError('Missing original calibration bytes: '+'c'*64)
        for failure in ('partial', 'width'):
            values = dict(calibration=dict(artifact, **(dict(status='partial', missing_indices=[0]) if failure=='partial' else {})), width={})
            with patch('bench.recurrent.forest_costs.archived_inputs', side_effect=[missing, (values,{})]), \
                 patch('bench.recurrent.forest_costs._requested_width', side_effect=ValueError('Missing original width bytes: '+'b'*64)) as width:
                with self.assertRaisesRegex(ValueError, 'complete measured' if failure=='partial' else 'Missing original width'):
                    comparison_inputs('archive', target, source_cell=source, records=args['records'], tokens=5)
                self.assertEqual(width.call_count, 0 if failure=='partial' else 1)

    def test_actual_missing_d4_table_uses_complete_b64_and_original_b32_width(self):
        archive = ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
        launch = ROOT/'docs/research/global_speculation_forest/experiments/20261204-huginn-middle12-d4-historical64/launch-evidence.tar.gz'
        with tarfile.open(launch) as tar:
            payload = decode_json_bytes('candidate-plan.json.gz', tar.extractfile('candidate-plan.json.gz').read())
        cells = {c['batch']:c for c in payload['cells'] if
                 (c['model'],c['draft'],c['workload']) == ('huginn-3.5b',4,'independent')}
        source, target = cells[64], cells[32]
        matrix = read_json(CONFIG)
        with TemporaryDirectory() as tmp:
            assets = Path(tmp)
            with tarfile.open(archive) as tar:
                manifest = json.load(tar.extractfile('manifest.json'))
                for checksum, path in ((matrix['canonical']['sha256'], assets/matrix['canonical']['path']),
                                       (matrix['independent_cohort_sha256'], assets/'cohort.json')):
                    item, = [r for r in manifest['files'] if r['sha256']==checksum]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(tar.extractfile(item['path']).read())
            records, _ = paired64.load_cases(matrix, assets, assets/'cohort.json', 'huginn-3.5b', 'independent', 32)
        with self.assertRaisesRegex(ValueError, '890c308692f2104d83c5dc92549da7a39e479499fdf82613c288451d838e4bf4'):
            archived_inputs(archive, target)
        original, _ = archived_inputs(archive, source)
        checksum = digest(original)
        values, provenance = comparison_inputs(archive, target, source_cell=source, records=records, tokens=128)
        self.assertEqual(values['calibration'], original['calibration'])
        self.assertEqual(provenance['width']['sha256'], '2380e5e163c412041acf418534a9a25bb8a3b629a301e026f18136a530f81943')
        costs, transfer = bind_costs(values, dict(original['calibration']['identity'], gpu_uuid='new-card'),
            target, records, 128, matrix, plan_sha=ORIGINAL_FROZEN_SHA)
        self.assertEqual(transfer['borrowed_ragged_geometry']['containment']['live_count_domains'], 288)
        self.assertTrue(transfer['scheduling_costs_approximate'])
        self.assertEqual(transfer['narrow_at'], 8)
        self.assertEqual(digest(original), checksum)
        for group in target['samples']:
            requests = [Request(str(i), records[k][0], 128) for i,k in enumerate(group)]
            for n in (1, 7, 16, 32):
                contexts = tuple(len(r.prompt)+i%128 for i,r in enumerate(requests[-n:]))
                self.assertGreater(costs['costs']['packed'].for_requests(requests)(contexts,3)[0], 0)
