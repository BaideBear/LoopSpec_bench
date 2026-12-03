from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, read_json
from scripts.audit_forest_probe import audit


SOURCE = ROOT / "docs/research/global_speculation_forest/experiments/20261203-execution-budget/b64.json.gz"


class ForestProbeAuditTests(TestCase):
    def test_atomic_cycle_accounting_is_separate_from_scheduler_quiet_coalescing(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-quiet-direct/001.json.gz'
        receipt=deepcopy(read_json(path));arm=receipt['arms']['ar_quiet'];label='loopspec_cycle_metadata'
        receipt['order']=['ar',label];receipt['arms']={'ar':receipt['arms']['ar'],label:arm}
        t=arm['timing'];t.pop('quiet_scheduling')
        cycles=t['recurrent_forwards']//8;bulk=7*cycles
        t['atomic_cycles']=dict(scheduler_steps=cycles,extra_forwards=7*cycles,
                               bulk_windows=cycles,bulk_forwards=bulk,max_span=7)
        arm['quiet_execution']=dict(mode='metadata',windows=cycles,core_forwards=bulk,
            core_rows=bulk*receipt['batch'],metadata_stages=cycles,mapping_shifts=6*cycles)
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):audit(path)
        # New receipts count causal phases separately; old receipts remain valid.
        t['atomic_cycles']['phases']=cycles
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):audit(path)
        for phases in (0,True,t['recurrent_forwards']+1,cycles+2*cycles):
            bad=deepcopy(receipt);bad['arms'][label]['timing']['atomic_cycles']['phases']=phases
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Atomic cycle'):audit(path)
        # Multiple phases per policy callback preserve total physical work.
        t['atomic_cycles'].update(scheduler_steps=cycles//2,extra_forwards=t['recurrent_forwards']-cycles//2)
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):audit(path)
        for change in (dict(extra_forwards=0),dict(bulk_windows=cycles-1),dict(bulk_forwards=bulk-1),
                       dict(scheduler_steps=True),dict(max_span=1)):
            bad=deepcopy(receipt);bad['arms'][label]['timing']['atomic_cycles'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Atomic cycle'):audit(path)
        for change in (dict(mapping_shifts=7*cycles),dict(mode='serial'),dict(core_forwards=bulk-1)):
            bad=deepcopy(receipt);bad['arms'][label]['quiet_execution'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Atomic cycle|[Bb]ulk quiet'):audit(path)

    def test_borrow_gates_require_online_progress_and_supported_candidates(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-local-quota/001.json.gz'
        receipt=read_json(path);label='feedback3r816raw_shared_events_borrow_quiet_metadata'
        receipt['order']=['ar',label];receipt['arms']={k:receipt['arms'][k] for k in receipt['order']}
        f=receipt['arms'][label]['timing']['forest'];f['config']['borrow_policy']='lagging_positive'
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):
            with self.assertRaisesRegex(ValueError,'Borrow gate'):audit(path)
        n=f['pruning']['borrowing_selection']['borrowed']
        f['pruning']['borrowing_gates']=dict(considered=n,rejected=0,rejected_nonpositive=0,
            rejected_ahead=0,accepted=n,accepted_nonpositive=0,accepted_ahead=0)
        for e in f['pruning']['trace']:
            if 'local_quota' in e:
                e['borrow_gate']=dict(remaining={k:127 for k in e['per_request']},
                    min_score={k:.2 if b else None for k,b in e['local_quota']['borrowed'].items()})
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):audit(path)
        for change in (dict(accepted=n+1),dict(accepted_nonpositive=1),dict(accepted_ahead=1),
                       dict(rejected_nonpositive=1),dict(considered=-1)):
            bad=deepcopy(receipt);bad['arms'][label]['timing']['forest']['pruning']['borrowing_gates'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Borrow gate'):audit(path)
        for kind in ('missing','nonpositive','ahead','unknown'):
            bad=deepcopy(receipt);events=bad['arms'][label]['timing']['forest']['pruning']['trace']
            e=next(e for e in events if 'local_quota' in e and any(e['local_quota']['borrowed'].values()))
            key=next(k for k,b in e['local_quota']['borrowed'].items() if b)
            if kind=='missing':e.pop('borrow_gate')
            elif kind=='nonpositive':e['borrow_gate']['min_score'][key]=0
            elif kind=='ahead':e['borrow_gate']['remaining'][key]=1
            else:e['borrow_gate']['remaining']['unknown']=1
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Borrow gate'):audit(path)

    def test_local_quota_borrowing_requires_conserved_evidence(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-quiet-bands/000.json.gz'
        receipt=read_json(path);label='feedback3r816rawlocal_shared_events_quiet_metadata'
        receipt['order']=['ar',label];receipt['arms']={k:receipt['arms'][k] for k in receipt['order']}
        f=receipt['arms'][label]['timing']['forest'];f['config'].update(allocation='global',reserve_local_budget=True)
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):
            with self.assertRaisesRegex(ValueError,'Local quota'):audit(path)
        passes=f['pruning']['root_draft']['selection_passes'];budget=passes*receipt['batch']*3
        f['pruning']['borrowing_selection']=dict(passes=passes,budget=budget,reserved=budget,borrowed=0,recipients=0,unused=0)
        for e in f['pruning']['trace']:
            if 'root_draft' in e:e['local_quota']=dict(reserved=e['per_request'].copy(),borrowed={k:0 for k in e['per_request']})
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):audit(path)
        for change in (dict(reserved=budget-1),dict(passes=passes+1),dict(recipients=1),dict(unused=-1)):
            bad=deepcopy(receipt);bad['arms'][label]['timing']['forest']['pruning']['borrowing_selection'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Local quota'):audit(path)
        for mutation in ('missing','changed'):
            bad=deepcopy(receipt);events=bad['arms'][label]['timing']['forest']['pruning']['trace']
            e=next(e for e in events if 'local_quota' in e)
            if mutation=='missing':e.pop('local_quota')
            else:e['local_quota']['borrowed'][next(iter(e['per_request']))]=1
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Local quota'):audit(path)

    def test_bulk_quiet_requires_actual_core_and_metadata_work(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-quiet-direct/001.json.gz'
        receipt=deepcopy(read_json(path));arm=receipt['arms']['ar_quiet']
        label='ar_quiet_metadata'
        receipt['order']=['ar',label];receipt['arms']={'ar':receipt['arms']['ar'],label:arm}
        q=arm['timing']['quiet_scheduling'];windows=4*(receipt['tokens']-1)
        core=q['coalesced_forwards']+windows
        arm['quiet_execution']=dict(mode='metadata',windows=windows,core_forwards=core,
            core_rows=core*receipt['batch'],metadata_stages=windows,mapping_shifts=q['coalesced_forwards'])
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):audit(path)
        for change in (dict(mode=None),dict(mode='serial'),dict(core_forwards=core-1),dict(core_rows=1),
                       dict(metadata_stages=core),dict(mapping_shifts=0),dict(windows=1)):
            bad=deepcopy(receipt);bad['arms'][label]['quiet_execution'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'[Bb]ulk quiet'):audit(path)

    def test_quiet_scheduler_cannot_hide_actual_core_calls(self):
        receipt=deepcopy(read_json(SOURCE))
        t=receipt['arms']['ar']['timing'];n=t['recurrent_forwards']
        t['quiet_scheduling']=dict(window=8,scheduler_steps=n,coalesced_forwards=0,max_span=1)
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):audit(SOURCE)
        for change in (dict(scheduler_steps=n-1),dict(coalesced_forwards=1),dict(max_span=9),
                       dict(window=True),dict(coalesced_forwards=-1),dict(scheduler_steps=0)):
            bad=deepcopy(receipt);bad['arms']['ar']['timing']['quiet_scheduling'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Quiet scheduling'):audit(SOURCE)

    def test_feedback_memory_requires_counters_and_actual_generation_calls(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-event-accounting/001.json.gz'
        receipt=read_json(path);label='feedback3r816raw_shared_events'
        receipt['order']=['ar',label];receipt['arms']={k:receipt['arms'][k] for k in receipt['order']}
        forest=receipt['arms'][label]['timing']['forest'];forest['config']['feedback_decay']=.5
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):
            with self.assertRaisesRegex(ValueError,'Feedback memory'):audit(path)
        forest['feedback_memory']={key:dict(updates=sum(c[a] for c in forest['generation'][key].values()
            for a in ('wait','extend','fork')),eligible_edges=0,raised_edges=0,raised_zero_edges=0,
            raised_computed_edges=0,matched_children=0,matched_progress=0) for key in forest['work']}
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):self.assertEqual(len(audit(path)),2)
        for change in (dict(updates=0),dict(raised_edges=1),dict(matched_children=1),
                       dict(matched_progress=1),dict(raised_computed_edges=1),dict(raised_zero_edges=1)):
            bad=deepcopy(receipt)
            bad['arms'][label]['timing']['forest']['feedback_memory']['development/0'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Feedback memory'):audit(path)

    def test_frontier_reuse_requires_conserved_rows_and_terminal_flush(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-tensor-state-bank/001.json.gz'
        receipt=read_json(path);label='wavefront'
        receipt['order']=['ar',label];receipt['arms']={k:receipt['arms'][k] for k in receipt['order']}
        t=receipt['arms'][label]['timing'];n=t['recurrent_forwards'];rows=t['loop_rows']
        state=dict(enabled=True,lookups=n,input_rows=rows,hits=0,hit_hidden_rows=0,hit_injected_rows=0,
                   stores=n,stored_rows=rows,flushes=n,materialized_hidden_rows=rows)
        receipt['arms'][label]['frontier_state']=state
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):self.assertEqual(len(audit(path)),2)
        for change in (dict(hits=n+1),dict(input_rows=rows-1),dict(materialized_hidden_rows=rows-1),
                       dict(hit_injected_rows=1),dict(flushes=n-1),dict(enabled=False)):
            bad=deepcopy(receipt);bad['arms'][label]['frontier_state'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaises(ValueError):audit(path)

    def test_root_floor_requires_evidence_and_rejects_lost_protected_requests(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-shared-coda/001.json.gz'
        receipt=read_json(path);label='feedback3r816raw_shared'
        receipt['order']=['ar',label];receipt['arms']={k:receipt['arms'][k] for k in receipt['order']}
        forest=receipt['arms'][label]['timing']['forest']
        forest['config']['reserve_root_draft']=True
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):
            with self.assertRaisesRegex(ValueError,'missing'):audit(path)
        forest['pruning']['root_draft']=dict(selection_passes=1,eligible_request_steps=2,
                                            lost_request_steps=0,protected_request_steps=2)
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):
            self.assertEqual(len(audit(path)),2)
        for mutate in (
            lambda f:f['pruning']['root_draft'].update(lost_request_steps=1),
            lambda f:f['pruning']['root_draft'].update(protected_request_steps=1),
            lambda f:f['pruning']['trace'][0].update(root_draft=dict(
                eligible=['development/0'],lost=[],protected=['development/0'])),
        ):
            bad=deepcopy(receipt);mutate(bad['arms'][label]['timing']['forest'])
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaises(ValueError):audit(path)

    def test_recycled_receipts_require_the_physical_cap_and_new_tail_budget(self):
        path = ROOT / 'docs/research/global_speculation_forest/experiments/20261204-rowcap-selective/001.json.gz'
        receipt = read_json(path)
        label = 'feedback3r816raw'
        receipt['order'] = ['ar', label]
        receipt['arms'] = {name:receipt['arms'][name] for name in receipt['order']}
        forest = receipt['arms'][label]['timing']['forest']
        forest['config']['budget_scope'] = 'capacity'
        forest['batch_capacity'],forest['cell_capacity'] = 64,256
        for event in forest['pruning']['trace']:
            event['budget'] = 256-len(event['per_request'])
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):
            self.assertEqual(len(audit(path)),2)
        for mutate in (
            lambda f,t: f.update(batch_capacity=32),
            lambda f,t: f.update(cell_capacity=320),
            lambda f,t: t.update(max_width=257),
            lambda f,t: f['pruning']['trace'][-1].update(budget=3*len(f['pruning']['trace'][-1]['per_request'])),
        ):
            bad=deepcopy(receipt);t=bad['arms'][label]['timing'];mutate(t['forest'],t)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaises(ValueError):audit(path)

    def test_rejects_changed_or_unallocated_deeper_readout(self):
        for actual, allocated in (([1,2], [1,2,3]), ([1,2,3], [1,2]), ([], [1,2,3])):
            receipt = deepcopy(read_json(SOURCE))
            receipt["allocated_draft_depths"] = allocated
            forest = receipt["arms"]["global2"]["timing"]["forest"]
            forest["config"]["readout_depths"] = [1,2,3]
            forest["draft_depths"] = actual
            with self.subTest(actual=actual, allocated=allocated), patch("scripts.audit_forest_probe.read_json", return_value=receipt):
                with self.assertRaisesRegex(ValueError, "readout depths"):
                    audit(SOURCE)

    def test_rejects_impossible_generation_counters(self):
        for counters in (dict(wait=1, extend=0, fork=0, proposed=0, created=0),
                         dict(wait=0, extend=1, fork=0, proposed=2, created=1),
                         dict(wait=0, extend=0, fork=1, proposed=2, created=2)):
            receipt = deepcopy(read_json(SOURCE))
            forest = receipt["arms"]["global2"]["timing"]["forest"]
            forest["config"]["branching"] = "single"
            forest["draft_depths"] = [1, 2]
            forest["generation"] = {key: {} for key in forest["work"]}
            forest["generation"][next(iter(forest["work"]))]["2"] = counters
            with self.subTest(counters=counters), patch("scripts.audit_forest_probe.read_json", return_value=receipt):
                with self.assertRaisesRegex(ValueError, "Generation actions"):
                    audit(SOURCE)

    def test_accepts_archived_same_card_evidence(self):
        rows = audit(SOURCE)
        self.assertEqual(len(rows), 7)
        self.assertEqual({r["gpu_uuid"] for r in rows}, {"GPU-deacbfb9-4b41-7164-082e-5cf5961071d8"})

    def test_rejects_false_output_work_speed_and_source_claims(self):
        original = read_json(SOURCE)
        mutations = [
            lambda r: r["arms"]["global2"]["timing"]["requests"][0].update(output_sha256="0" * 64),
            lambda r: r["arms"]["global2"]["timing"]["forest"].update(selected_cells=1),
            lambda r: r["arms"]["global2"].update(speedup=10),
            lambda r: r["sources"].update({"bench/recurrent/forest.py": "0" * 64}),
            lambda r: r["arms"]["global2"]["timing"].update(gamma=99),
        ]
        for index, mutate in enumerate(mutations):
            value = deepcopy(original)
            mutate(value)
            with self.subTest(index=index), patch("scripts.audit_forest_probe.read_json", return_value=value):
                with self.assertRaises(ValueError):
                    audit(SOURCE)
