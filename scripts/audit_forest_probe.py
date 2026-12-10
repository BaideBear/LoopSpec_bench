"""Reopen development receipts and verify shared-AR evidence and work accounting."""
import argparse
import csv
from hashlib import sha256
import math
from pathlib import Path
import subprocess

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent.matrix import sha256_file


def active_rule(config, active):
    for maximum, nodes, branching in config.get('active_bands', ()):
        if active <= maximum:
            return nodes, branching
    return config['prune_nodes'], config['branching']


def audit_load_control(forest, batch):
    cfg = forest['config']
    floor, threshold = cfg.get('minimum_candidates', 0), cfg.get('suffix_max_active')
    control = forest.get('load_control')
    if (type(floor) is not int or floor < 0 or threshold is not None and (
            type(threshold) is not int or threshold < 1)):
        raise ValueError('Load control configuration is invalid')
    bands = cfg.get('active_bands', ())
    if (not isinstance(bands,(list,tuple)) or any(
            not isinstance(b,(list,tuple)) or len(b)!=3 or type(b[0]) is not int or b[0]<1
            or type(b[1]) is not int or b[1]<0 or b[2] not in ('single','all') for b in bands)
            or [b[0] for b in bands]!=sorted({b[0] for b in bands})):
        raise ValueError('Load control active bands are invalid')
    if not floor and threshold is None and not bands:
        if control is not None:
            raise ValueError('Load control evidence exists without its configuration')
        return
    if (cfg['prune_nodes'] is None or cfg.get('budget_scope', 'active') != 'active'
            or cfg.get('reserve_root_draft') or cfg.get('reserve_local_budget')):
        raise ValueError('Load control configuration is invalid')
    if (control is None or set(control) != {'logical_prepares','suffix_enabled_prepares','transitions'}
            or type(control['logical_prepares']) is not int
            or control['logical_prepares'] != forest['steps']
            or type(control['suffix_enabled_prepares']) is not int):
        raise ValueError('Load control counters do not conserve scheduler steps')
    trace = control['transitions']; steps = forest['steps']; enabled_steps = 0
    if not trace or trace[0].get('step') != 0:
        raise ValueError('Load control must cover the initial active batch')
    for i, event in enumerate(trace):
        end = trace[i+1]['step'] if i+1 < len(trace) else steps
        if (set(event) != {'step','active','budget','suffix_enabled'} | ({'branching'} if bands else set())
                or any(type(event[k]) is not int for k in ('step','active','budget'))
                or not 0 <= event['step'] < end <= steps or not 1 <= event['active'] <= batch
                or event['budget'] != max(active_rule(cfg,event['active'])[0]*event['active'], floor)
                or bands and event['branching'] != active_rule(cfg,event['active'])[1]
                or type(event['suffix_enabled']) is not bool
                or event['suffix_enabled'] != (bool(forest['candidate_options'].get('suffix_budget',4))
                    and (threshold is None or event['active'] <= threshold))):
            raise ValueError('Load control transition violates its online active-count rule')
        enabled_steps += (end-event['step'])*event['suffix_enabled']
    if enabled_steps != control['suffix_enabled_prepares']:
        raise ValueError('Load control enabled duration disagrees with its transitions')
    for event in forest['pruning']['trace']:
        state = next(t for t in reversed(trace) if t['step'] <= event['step'])
        if state['active'] != len(event['per_request']) or state['budget'] != event['budget']:
            raise ValueError('Load control transitions disagree with pruning evidence')


def audit_lagging_priority(forest, tokens):
    state=forest.get('lagging_priority')
    mode=forest['config'].get('residency_priority','probability')
    enabled=mode in ('lagging','lagging_ties')
    if not enabled:
        if state is not None or any('lagging_rank' in e for e in forest['pruning']['trace']):
            raise ValueError('Lagging priority evidence exists outside its scope')
        return
    fields={'passes','unequal_passes','candidates','downweighted'}
    if mode=='lagging_ties':fields.add('zero_rank_candidates')
    if (state is None or set(state)!=fields or any(type(state[k]) is not int or state[k]<0 for k in fields)
            or state['passes']!=forest['pruning']['root_draft']['selection_passes']
            or not state['unequal_passes']<=state['passes']<=forest['steps']
            or not state['downweighted']<=state['candidates']<=forest['pruning']['proposed_node_steps']
            or not state['unequal_passes'] and state['downweighted']
            or mode=='lagging_ties' and state['zero_rank_candidates']>state['candidates']):
        raise ValueError('Lagging priority counters do not conserve online selections')
    for event in forest['pruning']['trace']:
        if 'lagging_rank' in event:
            r=event['lagging_rank']
            if set(r)!=set(event['per_request']) or any(type(v) is not int or not 1<=v<tokens for v in r.values()):
                raise ValueError('Lagging priority trace lacks current output budgets')


def audit_zero_pause(forest, depth):
    audit_competition_pause(forest,depth)
    threshold=forest['config'].get('pause_zero_min_active')
    state=forest.get('zero_pause')
    if threshold is None:
        if state is not None:
            raise ValueError('Zero-pause evidence exists outside its configured scope')
        return
    fields={'minimum_active','active_steps','new_pause_events','paused_cells','resumed_nodes','resume_progress'}
    if (type(threshold) is not int or threshold<1 or state is None or set(state)!=fields
            or any(type(state[k]) is not int or state[k]<0 for k in fields)
            or state['minimum_active']!=threshold or state['active_steps']>forest['steps']
            or state['paused_cells']!=forest['paused_node_steps']
            or forest['eligible_cells']-forest['selected_cells']!=state['paused_cells']
            or not state['resumed_nodes']<=state['new_pause_events']<=state['paused_cells']
            or state['resumed_nodes']!=forest['resumed_nodes']
            or state['resume_progress']>state['resumed_nodes']*(depth-1)
            or not state['active_steps'] and state['paused_cells']):
        raise ValueError('Zero-pause counters violate actual advance and resume accounting')


def audit_competition_pause(forest,depth):
    margin=forest['config'].get('pause_competition_margin')
    state=forest.get('competition_pause')
    if margin is None:
        if state is not None:raise ValueError('Competition-pause evidence outside its scope')
        return
    fields={'margin','passes','positive_node_steps','rejected_positive_node_steps','trace'}
    if (type(margin) not in (int,float) or not math.isfinite(margin) or margin<0
            or forest['config'].get('pause_zero_min_active') is None
            or not isinstance(forest.get('zero_pause'),dict)
            or state is None or set(state)!=fields or state['margin']!=margin
            or any(type(state[k]) is not int or state[k]<0 for k in fields-{'margin','trace'})
            or state['passes']!=forest['zero_pause']['active_steps']
            or state['positive_node_steps']>forest['eligible_cells']
            or not state['rejected_positive_node_steps']<=min(state['positive_node_steps'],forest['paused_node_steps'])
            or state['positive_node_steps']-state['rejected_positive_node_steps']>forest['selected_cells']
            or not state['passes'] and (state['positive_node_steps'] or state['trace'])):
        raise ValueError('Competition-pause counters violate positive-path execution accounting')
    trace=state['trace'];cutoff=math.exp(-margin)
    if not isinstance(trace,list) or len(trace)>16:
        raise ValueError('Competition-pause trace exceeds its bounded scope')
    previous=-1
    for event in trace:
        if (set(event)!={'step','witnesses'} or type(event['step']) is not int
                or not previous<event['step']<forest['steps'] or event['step']%16
                or not isinstance(event['witnesses'],list) or not 1<=len(event['witnesses'])<=4):
            raise ValueError('Competition-pause trace has invalid event boundaries')
        previous=event['step']
        for w in event['witnesses']:
            if (set(w)!={'key','completed','path_score','relative_score','edges'}
                    or type(w['completed']) is not int or not 0<=w['completed']<depth
                    or not isinstance(w['key'],(list,tuple)) or len(w['key'])!=2
                    or not isinstance(w['key'][0],str) or type(w['key'][1]) is not int or w['key'][1]<0
                    or type(w['path_score']) not in (int,float) or not 0<w['path_score']<=1
                    or type(w['relative_score']) not in (int,float) or not 0<=w['relative_score']<cutoff
                    or not isinstance(w['edges'],list) or not w['edges']):
                raise ValueError('Competition-pause witness lacks a positive, noncompetitive path')
            score=ratio=1.
            for edge in w['edges']:
                if (not isinstance(edge,list) or len(edge)!=2 or any(type(x) not in (int,float) for x in edge)
                        or not 0<edge[0]<=edge[1]<=1):
                    raise ValueError('Competition-pause edge lacks a valid sibling reference')
                score*=edge[0];ratio*=edge[0]/edge[1]
            if (not math.isclose(score,w['path_score'],rel_tol=1e-12,abs_tol=0.)
                    or not math.isclose(ratio,w['relative_score'],rel_tol=1e-12,abs_tol=0.)):
                raise ValueError('Competition-pause witness does not reproduce its path ratio')


def audit_allocator_placement(receipt):
    enabled=receipt.get('canonical_free_slots',False)
    signatures=set()
    for record in receipt['arms'].values():
        state=record.get('allocator_placement')
        if not enabled:
            if state is not None:raise ValueError('KV placement evidence outside declared mode')
            continue
        fields={'protocol','slots','before_sha256','after_sha256','no_live_requests'}
        if (state is None or set(state)!=fields or state['protocol']!='logical-kv-free-slots-after-warmup-v1'
                or type(state['slots']) is not int or state['slots']<1 or state['no_live_requests'] is not True
                or not isinstance(state['before_sha256'],str) or len(state['before_sha256'])!=64
                or state['after_sha256']!=digest(list(range(state['slots']-1,-1,-1)))):
            raise ValueError('KV placement is not a complete canonical pre-timing reset')
        signatures.add((state['slots'],state['after_sha256']))
    if enabled and len(signatures)!=1:
        raise ValueError('KV placement differs between timed arms')


def audit_shadow_cache(state, depth, batch):
    fields = ('prepares', 'selection_passes', 'peak_cached_nodes', 'peak_request_cached',
              'borrowing_passes', 'restorations', 'restored_loops', 'evicted', 'detached',
              'invalidated', 'dynamic_replacements', 'target_replacements')
    if (depth != 4 or state['kind'] != 'loopcache-active-chain-shadow-cache-v1'
            or state['allocation'] not in ('global', 'independent')
            or state['margin'] != .125 or state['executes_cached_branches'] is not False
            or state['confidence'] != 'current-child-logit-gap'
            or type(state['cache_per_request']) is not int or state['cache_per_request'] < 0
            or any(type(state[k]) is not int or state[k] < 0 for k in fields)
            or state['selection_passes'] > state['prepares']
            or state['borrowing_passes'] > state['selection_passes']
            or state['peak_cached_nodes'] > batch*state['cache_per_request']
            or state['peak_request_cached'] > state['peak_cached_nodes']
            or state['restored_loops'] > state['restorations']*depth*depth
            or len(state['trace']) > 24):
        raise ValueError('Invalid shadow cache execution or conservation evidence')
    if state['allocation'] == 'independent' and (
            state['borrowing_passes'] or state['peak_request_cached'] > state['cache_per_request']):
        raise ValueError('Independent shadow cache borrowed another request budget')
    if not state['cache_per_request'] and any(state[k] for k in fields[1:10]):
        raise ValueError('Zero-budget control has nonzero shadow cache work')
    for event in state['trace']:
        if (not 1 <= event['active'] <= batch or len(event['per_request']) != event['active']
                or event['budget'] != event['active']*state['cache_per_request']
                or any(type(n) is not int or n < 0 for n in event['per_request'].values())
                or sum(event['per_request'].values()) != event['cached']
                or not 0 < event['cached'] <= event['budget']
                or state['allocation'] == 'independent' and
                   any(n > state['cache_per_request'] for n in event['per_request'].values())):
            raise ValueError('Shadow cache trace exceeds actual active-request residency')


def audit_narrow_chain(state, depth, batch, decoded, request_rows=None):
    fields = ('queries','hits','seeded_nodes','completed_targets','discarded_complete_targets',
              'cascade_passes','cascade_extra_commits','dynamic_replacements','target_replacements','max_commit_burst')
    if (depth != 4 or state['kind'] != 'narrow-suffix-chain-v1' or state['lookahead'] not in (0,4)
            or state['target_depth'] != depth or state['draft_depths'] not in ([1,2,3],[2,3])
            or not 2 <= state['maximum_chain_width'] <= 5 or state['margin'] != .125
            or state['history'] != 'prompt_and_committed_only'
            or state['feedback'] != 'argmax_current_child_logit_gap'
            or state['allocation'] not in ('per_request_single_path_not_global',
                'global_execution_per_request_single_path','independent_execution_per_request_single_path',
                'global_admission_per_request_single_path','independent_admission_per_request_single_path')
            or any(type(state[k]) is not int or state[k] < 0 for k in fields)
            or not state['hits'] <= state['queries']
            or not state['hits'] <= state['seeded_nodes'] <= 4*state['hits']
            or not state['cascade_passes'] <= state['cascade_extra_commits'] <= 4*state['cascade_passes']
            or state['max_commit_burst'] > state['maximum_chain_width']
            or len(state['seed_trace']) > 24 or len(state['commit_trace']) > 24):
        raise ValueError('Invalid narrow-chain counters or execution scope')
    if state['lookahead']:
        if state['completed_targets'] != decoded + state['discarded_complete_targets']:
            raise ValueError('Narrow-chain target readouts do not conserve exact commits and discards')
        if bool(state['cascade_passes']) != (state['max_commit_burst'] > 1):
            raise ValueError('Narrow-chain cascade count contradicts its maximum burst')
    elif any(state[k] for k in fields[:7]) or state['seed_trace'] or state['commit_trace'] or state['max_commit_burst']:
        raise ValueError('Disabled suffix control contains enabled lookahead evidence')
    lengths = {r['request_id']: r['input_tokens'] for r in request_rows} if request_rows is not None else None
    for e in state['seed_trace']:
        if (not 1 <= len(e['nodes']) == len(e['tokens']) <= 4
                or len({tuple(key) for key in e['nodes']}) != len(e['nodes'])
                or any(key[0] != e['request'] for key in e['nodes'])
                or not len(e['nodes']) < e['width'] <= state['maximum_chain_width']
                or e['output_length'] < 1
                or lengths is not None and e['local_history_length'] != lengths[e['request']]+e['output_length']):
            raise ValueError('Narrow-chain seed trace does not describe local single-path retrieval')
    for e in state['commit_trace']:
        nodes=e['verified']
        if not 2 <= len(nodes) <= state['max_commit_burst'] or len({tuple(n['key']) for n in nodes}) != len(nodes):
            raise ValueError('Narrow-chain cascade trace has invalid committed keys')
        for i,node in enumerate(nodes):
            if (node['key'][0] != e['request'] or node['completed'] != depth
                    or i and (node['parent'] != nodes[i-1]['key']
                              or node['input_token'] != nodes[i-1]['token']
                              or node['position'] != nodes[i-1]['position']+1)):
                raise ValueError('Narrow-chain cascade violates verified prefix ancestry')


def audit_narrow_admission(state,timing,chain,depth,batch):
    fields=('steps','root_cells','existing_cells','selected_cells','proposed_nodes','admitted_nodes',
            'declined_nodes','expansion_cells','expansion_passes','borrowing_passes','max_rows',
            'feedback_agreements','feedback_disagreements')
    if (depth!=4 or state['kind']!='narrow-confidence-admission-v1'
            or state['allocation'] not in ('global','independent') or state['cells_per_request']!=3
            or state['confidence']!='suffix_frequency_times_cross_depth_winner_rank_not_probability'
            or state['mandatory']!='every_existing_node_no_execution_pause'
            or any(type(state[k]) is not int or state[k]<0 for k in fields)
            or state['steps']!=timing['recurrent_forwards'] or state['root_cells']!=timing['loop_steps']
            or state['selected_cells']!=timing['loop_rows']
            or state['selected_cells']!=state['existing_cells']+state['admitted_nodes']
            or state['proposed_nodes']!=state['admitted_nodes']+state['declined_nodes']
            or state['admitted_nodes']!=chain['seeded_nodes']
            or not state['root_cells']<=state['existing_cells']<=state['selected_cells']<=3*state['root_cells']+state['expansion_cells']
            or state['expansion_cells']>2*state['root_cells']
            or max(state['expansion_passes'],state['borrowing_passes'])>state['steps']
            or state['max_rows']!=timing['max_width'] or state['max_rows']>5*batch
            or chain['allocation']!=state['allocation']+'_admission_per_request_single_path'
            or len(state['trace'])>24 or state['allocation']=='independent' and state['borrowing_passes']):
        raise ValueError('Narrow admission execution/conservation evidence is invalid')
    for e in state['trace']:
        per=e['per_request']
        if (not 1<=e['step']<=state['steps'] or not 1<=e['active']<=batch or len(per)!=e['active']
                or e['base_budget']!=3*e['active'] or e['budget']!=max(e['base_budget'],e['existing'])
                or sum(v['existing'] for v in per.values())!=e['existing']
                or sum(v['proposals'] for v in per.values())!=e['proposed']
                or sum(v['admitted'] for v in per.values())!=e['admitted']
                or e['selected']!=e['existing']+e['admitted'] or e['selected']>e['budget']
                or e['all_existing_advanced'] is not True
                or e['borrowing']!=any(v['existing']+v['admitted']>max(3,v['existing']) for v in per.values())):
            raise ValueError('Narrow admission trace hides carry or lost existing work')
        chosen=[];rejected=[]
        for rid,v in per.items():
            scores=v['scores']
            if (type(v['existing']) is not int or not 1<=v['existing']<=5
                    or not 0<=v['admitted']<=v['proposals']<=4 or v['existing']+v['admitted']>5
                    or len(scores)!=v['proposals'] or len(v['keys'])!=v['admitted']
                    or len({tuple(k) for k in v['keys']})!=len(v['keys'])
                    or any(k[0]!=rid for k in v['keys'])
                    or any(not math.isfinite(s) or not 0<=s<=1 for s in scores)
                    or any(a<b for a,b in zip(scores,scores[1:]))
                    or state['allocation']=='independent' and v['existing']+v['admitted']>max(3,v['existing'])):
                raise ValueError('Narrow admission violated ancestor prefix or independent share')
            chosen.extend(scores[:v['admitted']]);rejected.extend(scores[v['admitted']:])
        if state['allocation']=='global' and (e['admitted']!=min(e['proposed'],e['budget']-e['existing'])
                or chosen and rejected and min(chosen)<max(rejected)):
            raise ValueError('Global admission did not prioritize highest causal confidence')


def audit_narrow_budget(state, timing, depth, batch):
    protected = state['kind'] == 'narrow-feedback-budget-v2'
    expanded = state.get('expansion_cells', 0) if protected else 0
    fields=('steps','candidate_cells','selected_cells','paused_node_steps','resumed_nodes','resume_progress',
            'borrowing_passes','max_rows','root_cells','feedback_agreements','feedback_disagreements')
    if (depth != 4 or state['kind'] not in ('narrow-feedback-budget-v1','narrow-feedback-budget-v2')
            or state['allocation'] not in ('global','independent') or state['cells_per_request'] != 3
            or state['mandatory'] != 'one_exact_root_per_request'
            or state['confidence'] != 'suffix_frequency_and_cross_depth_winner_gap_rank_not_probability'
            or any(type(state[k]) is not int or state[k] < 0 for k in fields)
            or state['steps'] != timing['recurrent_forwards']
            or state['root_cells'] != timing['loop_steps']
            or state['selected_cells'] != timing['loop_rows']
            or state['selected_cells']+state['paused_node_steps'] != state['candidate_cells']
            or not state['root_cells'] <= state['selected_cells'] <= 3*state['root_cells']+expanded
            or state['max_rows'] != timing['max_width'] or state['max_rows'] > (5 if protected else 3)*batch
            or state['borrowing_passes'] > state['steps']
            or state['resumed_nodes'] > state['paused_node_steps']
            or state['resume_progress'] > (depth-1)*state['resumed_nodes']
            or state['feedback_agreements']+state['feedback_disagreements'] > state['selected_cells']
            or len(state['trace']) > 24):
        raise ValueError('Narrow budget execution or conservation evidence is invalid')
    if 'protection' in state:
        more=('protected_cells','expansion_passes','expansion_cells','invested_candidates','invested_paused','unit_rank_paused')
        if (any(type(state[k]) is not int or state[k]<0 for k in more)
                or not state['root_cells'] <= state['protected_cells'] <= state['selected_cells']
                or state['expansion_passes'] > state['steps']
                or state['expansion_cells'] > 2*state['root_cells']
                or state['invested_candidates'] > state['candidate_cells']
                or state['invested_paused'] > min(state['invested_candidates'],state['paused_node_steps'])
                or state['unit_rank_paused'] > state['paused_node_steps']):
            raise ValueError('Narrow protected-prefix counters do not conserve work')
        if protected:
            if (state['protection']!='invested_or_unit_rank_prefix' or state['invested_paused'] or state['unit_rank_paused']):
                raise ValueError('Protected prefix was paused or its scope is missing')
        elif (state['protection']!='none' or state['protected_cells']!=state['root_cells']
                or state['expansion_passes'] or state['expansion_cells']):
            raise ValueError('Hard cap silently expanded its budget')
    elif protected:
        raise ValueError('Protected-prefix evidence missing')
    if state['allocation']=='independent' and state['borrowing_passes']:
        raise ValueError('Equal-budget narrow control borrowed another request cells')
    for e in state['trace']:
        if protected:
            reserved=e['protected_per_request'];quotas=e['optional_quotas']
            if (set(reserved)!=set(e['per_request']) or e['base_budget']!=3*e['active']
                    or any(type(v) is not int or not 1<=v<=e['per_request'][k] for k,v in reserved.items())
                    or e['budget']!=max(e['base_budget'],sum(reserved.values()))
                    or e['all_protected_selected'] is not True):
                raise ValueError('Protected-prefix trace hides a cap or drops protected work')
            if state['allocation']=='independent':
                if (not isinstance(quotas,dict) or set(quotas)!=set(reserved)
                        or sum(quotas.values())>e['budget']
                        or any(type(q) is not int or not reserved[k]<=q<=max(3,reserved[k])
                               or e['per_request'][k]>q for k,q in quotas.items())):
                    raise ValueError('Equal protected control exceeds its matched optional quota')
            elif quotas is not None:
                raise ValueError('Global protected control reports independent quotas')
        if (not 1 <= e['step'] <= state['steps'] or not 1 <= e['active'] <= batch
                or not protected and e['budget'] != 3*e['active'] or len(e['per_request']) != e['active']
                or any(type(n) is not int or not 1 <= n <= 5 for n in e['per_request'].values())
                or sum(e['per_request'].values()) != e['selected']
                or not e['active'] <= e['selected'] <= min(e['candidates'],e['budget'])
                or e['all_exact_roots_selected'] is not True
                or not math.isfinite(e['min_selected_score']) or not 0 <= e['min_selected_score'] <= 1
                or not 1 <= len(e['witnesses']) <= 4
                or not protected and state['allocation']=='independent' and any(n>3 for n in e['per_request'].values())):
            raise ValueError('Narrow budget trace violates shared or reserved resources')
        for w in e['witnesses']:
            if (not 0 <= w['loop'] < depth or not math.isfinite(w['score']) or not 0 <= w['score'] <= 1
                    or not w['exact_root'] and (w['parent_completed'] is None or not (
                        w['parent_completed'] > w['loop'] or
                        w['parent_completed'] == w['loop'] and w['parent_selected']))):
                raise ValueError('Narrow budget selected a node without its exact parent KV')


def audit(path):
    receipt = read_json(path)
    if (receipt["kind"], receipt["status"], receipt["role"], receipt["stage"]) != (
        "forest-development-probe-v1", "complete", "development_only_not_mixed64", "complete",
    ):
        raise ValueError("Probe is not a completed development receipt")
    revision = receipt["code_commit"]
    for name, checksum in receipt["sources"].items():
        source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{name}"])
        if sha256(source).hexdigest() != checksum:
            raise ValueError("Producer source differs from pinned commit")
    audit_allocator_placement(receipt)
    reference = receipt["arms"]["ar"]["sequences"]
    batch, tokens = receipt["batch"], receipt["tokens"]
    if len(reference) != batch or len(receipt["input_ids"]) != batch:
        raise ValueError("Missing AR request token evidence")
    if set(receipt["order"]) != set(receipt["arms"]) or len(set(receipt["order"])) != len(receipt["order"]):
        raise ValueError("Incomplete or repeated timed arms")
    if receipt.get('readout_comparison'):
        requested = receipt['requested_arms']
        from scripts.probe_forest import readout_arm_runs
        expected_order = [label for _, _, label in readout_arm_runs(requested, True)]
        if not requested or requested[0] != 'ar' or receipt['order'] != expected_order:
            raise ValueError('Readout comparison lacks complete ordered pairs')
    expected = [digest(ids) for ids in reference]
    rows = []
    for arm in receipt["order"]:
        record = receipt["arms"][arm]
        base_arm = arm.rsplit('/', 1)[0] if receipt.get('readout_comparison') and '/' in arm else arm
        readout = record.get('draft_readout')
        if receipt.get('readout_comparison') and readout is None:
            raise ValueError('Readout comparison lacks backend counters')
        if readout is not None:
            expected_backend = arm.rsplit('/', 1)[1] if receipt.get('readout_comparison') and '/' in arm else 'legacy'
            if (set(readout) != {'backend','calls','rows'} or readout['backend'] != expected_backend
                    or any(type(readout[k]) is not int or readout[k] < 0 for k in ('calls','rows'))
                    or readout['rows'] < readout['calls']
                    or not readout['calls'] and readout['rows']
                    or readout['backend'] == 'legacy' and (readout['calls'] or readout['rows'])
                    or readout['backend'] == 'fused' and not readout['calls']):
                raise ValueError('Readout backend counters differ from actual mode')
        t = record["timing"]
        if base_arm.startswith('shadowcache_'):
            state = t.get('shadow_cache')
            if state is None:
                raise ValueError('Missing shadow cache diagnostics')
            audit_shadow_cache(state, 32 if receipt['model'] == 'huginn-3.5b' else 4, batch)
        if record["status"] != "ok" or record["first_differences"] != [None] * batch:
            raise ValueError("Probe has a token disagreement")
        if (t["output_tokens"], t["max_forward_requests"]) != (batch * tokens, batch):
            raise ValueError("Probe did not execute the full batch")
        decoded = batch * (tokens - 1)
        depth = 32 if receipt["model"] == "huginn-3.5b" else 4
        if base_arm.startswith(('chain_suffix','chain_budget','chain_admit')):
            if 'narrow_chain' not in t:
                raise ValueError('Narrow-chain diagnostics missing')
            audit_narrow_chain(t['narrow_chain'], depth, batch, decoded, t['requests'])
        if base_arm.startswith('chain_admit'):
            if 'narrow_admission' not in t:raise ValueError('Missing narrow admission evidence')
            audit_narrow_admission(t['narrow_admission'],t,t['narrow_chain'],depth,batch)
        if base_arm.startswith('chain_budget'):
            if 'narrow_budget' not in t:
                raise ValueError('Narrow budget diagnostics missing')
            audit_narrow_budget(t['narrow_budget'], t, depth, batch)
            if t['narrow_chain']['allocation'] != t['narrow_budget']['allocation']+'_execution_per_request_single_path':
                raise ValueError('Narrow candidate and execution allocation scopes disagree')
        steps, cells = (sum(r[field] for r in t["requests"]) for field in ("loop_steps", "loop_rows"))
        if (decoded, steps, cells) != (t["decoded_tokens"], t["loop_steps"], t["loop_rows"]) or not 0 < steps <= cells:
            raise ValueError("Invalid or inconsistent recurrent work counters")
        if not math.isclose(t["gamma"], depth * decoded / steps) or not math.isclose(
            t["loop_rows_per_decoded_token"], cells / decoded
        ):
            raise ValueError("Derived work metrics differ from executed work")
        if arm == "ar" and (steps, cells) != (depth * decoded, depth * decoded):
            raise ValueError("Reference did not execute full-depth AR work")
        if base_arm.endswith('_quiet') and not t.get('quiet_scheduling'):
            raise ValueError('Quiet scheduling evidence is missing')
        if quiet := t.get('quiet_scheduling'):
            fields = {'window', 'scheduler_steps', 'coalesced_forwards', 'max_span'}
            if (set(quiet) != fields or any(type(quiet[k]) is not int for k in fields)
                    or not 1 <= quiet['max_span'] <= quiet['window']
                    or quiet['window'] < 2 or quiet['scheduler_steps'] < 1
                    or quiet['coalesced_forwards'] < 0
                    or quiet['scheduler_steps'] + quiet['coalesced_forwards'] != t['recurrent_forwards']
                    or quiet['coalesced_forwards'] > quiet['scheduler_steps']*(quiet['max_span']-1)):
                raise ValueError('Quiet scheduling does not conserve actual recurrent forwards')
        atomic = t.get('atomic_cycles')
        if base_arm.endswith(('_cycle_serial', '_cycle_metadata')) and not atomic:
            raise ValueError('Atomic cycle evidence is missing')
        if atomic:
            fields = {'scheduler_steps', 'extra_forwards', 'bulk_windows', 'bulk_forwards', 'max_span'}
            if 'phases' in atomic:
                fields.add('phases')
            if (set(atomic) != fields or any(type(atomic[k]) is not int or atomic[k] < 0 for k in fields)
                    or t.get('quiet_scheduling') or atomic['scheduler_steps'] < 1
                    or not 1 <= atomic['max_span'] <= depth
                    or atomic['scheduler_steps'] + atomic['extra_forwards'] != t['recurrent_forwards']
                    or not 2*atomic['bulk_windows'] <= atomic['bulk_forwards'] <= t['recurrent_forwards']
                    or atomic['bulk_forwards'] > atomic['bulk_windows']*atomic['max_span']
                    or atomic['bulk_forwards']-atomic['bulk_windows'] > atomic['extra_forwards']):
                raise ValueError('Atomic cycle counters do not conserve actual core work')
            if 'phases' in atomic and (
                    not atomic['scheduler_steps'] <= atomic['phases'] <= t['recurrent_forwards']
                    or atomic['bulk_forwards']-atomic['bulk_windows'] > t['recurrent_forwards']-atomic['phases']):
                raise ValueError('Atomic cycle phases hide or invent interior core work')
        if base_arm.endswith(('_quiet_serial', '_quiet_metadata', '_cycle_serial', '_cycle_metadata')) and not record.get('quiet_execution'):
            raise ValueError('Bulk quiet execution evidence is missing')
        if bulk := record.get('quiet_execution'):
            fields = {'windows', 'core_forwards', 'core_rows', 'metadata_stages', 'mapping_shifts'}
            if (set(bulk) != fields | {'mode'} or bulk['mode'] not in (None, 'serial', 'metadata')
                    or any(type(bulk[k]) is not int or bulk[k] < 0 for k in fields)):
                raise ValueError('Bulk quiet execution has invalid counters')
            if (base_arm.endswith(('_quiet_serial', '_cycle_serial')) and bulk['mode'] != 'serial'
                    or base_arm.endswith(('_quiet_metadata', '_cycle_metadata')) and bulk['mode'] != 'metadata'):
                raise ValueError('Bulk quiet execution mode differs from the declared arm')
            if bulk['mode'] is None:
                if any(bulk[k] for k in fields):
                    raise ValueError('Disabled bulk quiet execution recorded work')
            else:
                quiet = t.get('quiet_scheduling')
                if atomic:
                    if (bulk['windows'] != atomic['bulk_windows']
                            or bulk['core_forwards'] != atomic['bulk_forwards']):
                        raise ValueError('Atomic cycle and bulk execution counters disagree')
                    skipped = atomic['bulk_forwards'] - atomic['bulk_windows']
                    bound = atomic['extra_forwards']
                    max_span = atomic['max_span']
                elif quiet:
                    skipped = quiet['coalesced_forwards']
                    bound = quiet['scheduler_steps']
                    max_span = quiet['max_span']
                else:
                    raise ValueError('Bulk quiet execution has no scheduling evidence')
                if (receipt['model'] != 'huginn-3.5b'
                        or not bulk['windows'] <= bound
                        or bulk['core_forwards'] != skipped + bulk['windows']
                        or not 2*bulk['windows'] <= bulk['core_forwards'] <= t['recurrent_forwards']
                        or bulk['core_forwards'] > bulk['windows']*max_span
                        or not bulk['core_forwards'] <= bulk['core_rows'] <= cells
                        or bulk['metadata_stages'] != (bulk['windows'] if bulk['mode']=='metadata' else bulk['core_forwards'])
                        or bulk['mapping_shifts'] != (skipped if bulk['mode']=='metadata' else 0)):
                    raise ValueError('Bulk quiet execution does not conserve actual core/staging work')
        for index, (r, ids, output_hash) in enumerate(zip(t["requests"], receipt["input_ids"], expected, strict=True)):
            if (r["request_id"], r["input_sha256"], r["output_sha256"], r["output_tokens"]) != (
                f"development/{index}", digest(ids), output_hash, tokens,
            ) or len(reference[index]) != tokens:
                raise ValueError("Request, input or output differs from same-GPU AR")
        elapsed = t["batch_seconds"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid elapsed time")
        rate = batch * tokens / elapsed
        ar_rate = batch * tokens / receipt["arms"]["ar"]["timing"]["batch_seconds"]
        if not math.isclose(record["tokens_per_second"], rate) or not math.isclose(record["speedup"], rate / ar_rate):
            raise ValueError("Reported speed differs from measured time")
        if physical := record.get('physical_readout'):
            if (receipt['model'] != 'huginn-3.5b'
                    or set(physical) != {'selective_vocabulary_head', 'coda_rows', 'vocabulary_rows', 'requested_rows'}
                    or type(physical['selective_vocabulary_head']) is not bool
                    or any(type(physical[k]) is not int or physical[k] < 0
                           for k in ('coda_rows', 'vocabulary_rows', 'requested_rows'))
                    or not decoded <= physical['requested_rows'] <= physical['vocabulary_rows'] <= physical['coda_rows']
                    or physical['vocabulary_rows'] != physical[
                        'requested_rows' if physical['selective_vocabulary_head'] else 'coda_rows']):
                raise ValueError('Physical coda/head work does not match requested logits')
        if state := record.get('physical_state'):
            fields={'enabled','allocated_bytes','hidden_rows_stored','hidden_rows_gathered',
                    'injected_rows_stored','injected_rows_gathered'}
            if (set(state) != fields or type(state['enabled']) is not bool
                    or any(type(state[k]) is not int or state[k] < 0 for k in fields-{'enabled'})):
                raise ValueError('Malformed physical state-bank evidence')
            if state['enabled']:
                if (state['hidden_rows_gathered'] != cells or state['hidden_rows_stored'] <= cells
                        or not state['allocated_bytes']
                        or receipt['model']=='huginn-3.5b' and (
                            state['injected_rows_gathered'] != cells
                            or state['hidden_rows_stored']-cells != state['injected_rows_stored'])
                        or receipt['model']!='huginn-3.5b' and (
                            state['injected_rows_gathered'] or state['injected_rows_stored'])):
                    raise ValueError('State-bank physical copies differ from executed model rows')
            elif any(state[k] for k in fields-{'enabled','allocated_bytes'}):
                raise ValueError('Disabled tensor storage recorded executed copies')
        if frontier := record.get('frontier_state'):
            fields={'enabled','lookups','input_rows','hits','hit_hidden_rows','hit_injected_rows',
                    'stores','stored_rows','flushes','materialized_hidden_rows'}
            if (set(frontier) != fields or type(frontier['enabled']) is not bool
                    or any(type(frontier[k]) is not int or frontier[k] < 0 for k in fields-{'enabled'})):
                raise ValueError('Malformed frontier state reuse evidence')
            if frontier['enabled']:
                if (frontier['lookups'] != t['recurrent_forwards'] or frontier['stores'] != frontier['lookups']
                        or frontier['input_rows'] != cells or frontier['stored_rows'] != cells
                        or frontier['hits'] > frontier['lookups']
                        or frontier['flushes'] + frontier['hits'] != frontier['lookups']
                        or frontier['materialized_hidden_rows'] + frontier['hit_hidden_rows'] != cells
                        or frontier['hit_injected_rows'] != (frontier['hit_hidden_rows']
                            if receipt['model']=='huginn-3.5b' else 0)):
                    raise ValueError('Frontier state reuse does not conserve executed rows and forwards')
            elif any(frontier[k] for k in fields-{'enabled'}):
                raise ValueError('Disabled frontier cache recorded state reuse work')
        forest = t.get("forest")
        wasted = None
        if forest:
            audit_load_control(forest, batch)
            if "draft_depths" in forest or "readout_depths" in forest["config"]:
                depths = forest.get("draft_depths", [])
                requested = forest["config"].get("readout_depths") or ([4, 8] if depth == 32 else [1, 2])
                if forest["config"].get("checkpoints") == "last":
                    requested = requested[-1:]
                if (list(depths) != list(requested) or any(type(d) is not int or not 0 < d < depth for d in depths)
                        or sorted(set(depths)) != list(depths)
                        or not set(depths) <= set(receipt.get("allocated_draft_depths", depths))):
                    raise ValueError("Forest readout depths differ from the declared checkpoints or allocated coda")
            work = forest["work"]
            if "suffix" in forest:
                if set(forest["suffix"]) != set(work):
                    raise ValueError("Suffix evidence misses requests")
                fields = {"queries", "created", "skipped_root_queries", "eligible", "below_threshold",
                          "triggered", "matched_children", "matched_progress", "executed", "committed",
                          "discarded", "outstanding"}
                for key, s in forest["suffix"].items():
                    if (set(s) != fields or any(type(v) is not int or v < 0 for v in s.values())
                            or s["executed"] != s["committed"]+s["discarded"]+s["outstanding"]
                            or any(s[k] > work[key][k] for k in ("executed","committed","discarded","outstanding"))
                            or s["matched_children"] > s["created"]
                            or s["matched_progress"] > s["matched_children"]*depth
                            or s["eligible"] != s["triggered"]+s["below_threshold"]
                            or (forest["config"].get("suffix_trigger") == "draft"
                                and s["queries"] != s["triggered"])):
                        raise ValueError("Suffix evidence violates actual work or trigger accounting")
            if "generation" in forest:
                if set(forest["generation"]) != set(work):
                    raise ValueError("Generation evidence misses requests")
                for by_depth in forest["generation"].values():
                    for depth_key, counters in by_depth.items():
                        if (int(depth_key) not in forest["draft_depths"]
                                or set(counters) != {"wait", "extend", "fork", "proposed", "created"}
                                or any(type(v) is not int or v < 0 for v in counters.values())
                                or counters["proposed"] != counters["extend"] + 2*counters["fork"]
                                or (forest["config"]["branching"] == "single" and counters["fork"]
                                    and not any(e.get('branching')=='all' for e in
                                                forest.get('load_control',{}).get('transitions',())))
                                or (int(depth_key) == max(forest["draft_depths"]) and counters["wait"])):
                            raise ValueError("Generation actions violate their checkpoint or branching controls")
            if 'feedback_memory' in forest or forest['config'].get('feedback_decay') is not None:
                memory = forest.get('feedback_memory', {})
                decay = forest['config'].get('feedback_decay')
                if (set(memory) != set(work) or decay is not None and (
                    type(decay) not in (int, float) or not math.isfinite(decay) or not 0 < decay < 1
                    or forest['config'].get('prune_nodes') is None or forest['config'].get('winner_only_feedback'))):
                    raise ValueError('Feedback memory is missing requests or has an invalid scope')
                fields={'updates','eligible_edges','raised_edges','raised_zero_edges','raised_computed_edges',
                        'matched_children','matched_progress'}
                for key, counters in memory.items():
                    calls=sum(c.get(a,0) for c in forest.get('generation',{}).get(key,{}).values()
                              for a in ('wait','extend','fork'))
                    if (set(counters) != fields or any(type(v) is not int or v < 0 for v in counters.values())
                            or decay is None and any(counters.values())
                            or decay is not None and counters['updates'] != calls
                            or not counters['raised_zero_edges'] <= counters['raised_edges'] <= counters['eligible_edges']
                            or counters['raised_computed_edges'] > counters['raised_edges']
                            or counters['matched_children'] > counters['raised_edges']
                            or counters['matched_progress'] > counters['matched_children']*depth):
                        raise ValueError('Feedback memory counters violate observed draft or commit events')
            if forest['config'].get('skip_feedback_confidence') is not None:
                gates = forest.get('readout_gates', {})
                if set(gates) != set(work):
                    raise ValueError('Conditional readout evidence misses requests')
                for key, by_depth in gates.items():
                    for depth_key, counters in by_depth.items():
                        emitted = forest['generation'][key].get(depth_key, {})
                        calls = sum(emitted.get(action, 0) for action in ('wait', 'extend', 'fork'))
                        if (int(depth_key) not in forest['draft_depths']
                                or set(counters) != {'eligible', 'executed', 'skipped'}
                                or any(type(v) is not int or v < 0 for v in counters.values())
                                or counters['eligible'] != counters['executed'] + counters['skipped']
                                or calls > counters['executed']
                                or (int(depth_key) == min(forest['draft_depths']) and counters['skipped'])):
                            raise ValueError('Conditional readout counters violate checkpoint accounting')
            if set(work) != {r["request_id"] for r in t["requests"]}:
                raise ValueError("Forest work misses requests")
            if sum(w["executed"] for w in work.values()) != t["loop_rows"] or forest["selected_cells"] != t["loop_rows"]:
                raise ValueError("Forest rows differ from actual runtime work")
            for r in t["requests"]:
                w = work[r["request_id"]]
                if w["outstanding"] or w["executed"] != w["committed"] + w["discarded"] or w["executed"] != r["loop_rows"]:
                    raise ValueError("Forest committed/discarded work is not conserved")
            wasted = sum(w["discarded"] for w in work.values()) / t["decoded_tokens"]
            if forest["config"].get("layout") == "tree":
                layout = forest["physical_layout"]
                if (layout["forwards"], layout["cells"]) != (t["recurrent_forwards"], cells) or not (
                    0 < layout["chains"] <= cells
                ):
                    raise ValueError("Forest native packing did not execute every planned cell")
            if (n := forest["config"].get("prune_nodes")) is not None:
                zero_pause=forest['config'].get('pause_zero_min_active') is not None
                expected_scope=('batch_confidence_residency_competition_pause'
                    if forest['config'].get('pause_competition_margin') is not None
                    else 'batch_confidence_residency_zero_pause' if zero_pause else 'batch_confidence_pruning')
                if forest['scope']!=expected_scope or not zero_pause and forest['paused_node_steps']:
                    raise ValueError('Confidence residency scope differs from its advance policy')
                audit_zero_pause(forest,depth)
                audit_lagging_priority(forest,tokens)
                root_floor = forest['config'].get('reserve_root_draft', False)
                if root_floor and (forest['config']['allocation'] != 'global' or n < 1):
                    raise ValueError('Root draft protection needs a feasible global budget')
                protection = forest['pruning'].get('root_draft')
                if protection is not None:
                    fields={'selection_passes','eligible_request_steps','lost_request_steps','protected_request_steps'}
                    if (set(protection) != fields or any(type(v) is not int or v < 0 for v in protection.values())
                            or protection['lost_request_steps'] > protection['eligible_request_steps']
                            or protection['protected_request_steps'] > protection['eligible_request_steps']
                            or root_floor and (protection['lost_request_steps']
                                or protection['protected_request_steps'] != protection['eligible_request_steps'])
                            or not root_floor and protection['protected_request_steps']):
                        raise ValueError('Root draft protection counters violate the declared floor')
                elif root_floor:
                    raise ValueError('Root draft protection is missing its selection evidence')
                recycled = forest['config'].get('budget_scope', 'active') == 'capacity'
                local_floor = forest['config'].get('reserve_local_budget', False)
                borrowing = forest['pruning'].get('borrowing_selection')
                if local_floor:
                    fields={'passes','budget','reserved','borrowed','recipients','unused'}
                    if (forest['config']['allocation'] != 'global' or n < 1 or recycled or root_floor
                            or forest['config'].get('residency_priority','probability') != 'probability'
                            or borrowing is None or set(borrowing) != fields
                            or any(type(v) is not int or v < 0 for v in borrowing.values())
                            or protection is None or protection['lost_request_steps']
                            or borrowing['passes'] != protection['selection_passes']
                            or not borrowing['passes']*n <= borrowing['budget'] <= borrowing['passes']*batch*n
                            or borrowing['reserved']+borrowing['borrowed']+borrowing['unused'] != borrowing['budget']
                            or borrowing['recipients'] > borrowing['borrowed']
                            or borrowing['recipients']*n > borrowing['reserved']):
                        raise ValueError('Local quota borrowing violates its scope or selection accounting')
                elif borrowing is not None:
                    raise ValueError('Local quota borrowing evidence exists without its config')
                borrow_mode=forest['config'].get('borrow_policy','all')
                gates=forest['pruning'].get('borrowing_gates')
                if borrow_mode not in ('all','positive','lagging','lagging_positive') or (
                    borrow_mode != 'all' and not local_floor
                ):
                    raise ValueError('Borrow gate has an unsupported scope')
                if local_floor and ('borrow_policy' in forest['config'] or gates is not None):
                    fields={'considered','rejected','rejected_nonpositive','rejected_ahead',
                            'accepted','accepted_nonpositive','accepted_ahead'}
                    if (gates is None or set(gates) != fields
                            or any(type(v) is not int or v < 0 for v in gates.values())
                            or gates['accepted'] != borrowing['borrowed']
                            or gates['accepted']+gates['rejected'] != gates['considered']
                            or max(gates['rejected_nonpositive'],gates['rejected_ahead']) > gates['rejected']
                            or gates['rejected'] > gates['rejected_nonpositive']+gates['rejected_ahead']
                            or max(gates['accepted_nonpositive'],gates['accepted_ahead']) > gates['accepted']
                            or 'positive' in borrow_mode and gates['accepted_nonpositive']
                            or 'positive' not in borrow_mode and gates['rejected_nonpositive']
                            or 'lagging' in borrow_mode and gates['accepted_ahead']
                            or 'lagging' not in borrow_mode and gates['rejected_ahead']):
                        raise ValueError('Borrow gate counters violate selection or their declared conditions')
                elif gates is not None:
                    raise ValueError('Borrow gate evidence exists without a local quota')
                if recycled and (forest.get('batch_capacity') != batch
                        or forest.get('cell_capacity') != batch*(n+1)
                        or t['max_width'] > forest['cell_capacity']):
                    raise ValueError('Recycled budget differs from the declared batch or physical row cap')
                for event in forest["pruning"]["trace"]:
                    counts = list(event["per_request"].values())
                    budget = (forest['cell_capacity']-len(counts) if recycled else
                              max(len(counts)*active_rule(forest['config'],len(counts))[0],
                                  forest['config'].get('minimum_candidates', 0)))
                    base, extra = divmod(budget, len(counts))
                    limits = [base + ((i-event['step']) % len(counts) < extra) for i in range(len(counts))]
                    if (event["budget"] != budget or event["kept"] != sum(counts)
                            or not 0 <= sum(counts) <= event["budget"]
                            or any(type(count) is not int or count < 0 for count in counts)
                            or (forest["config"]["allocation"] == "independent"
                                and any(count > limit for count,limit in zip(counts,limits)))
                            or (event["cutoff"] is not None and event["cutoff"] < forest["config"]["min_confidence"])):
                        raise ValueError("Confidence allocation violates its frozen budget or threshold")
                    if observed := event.get('root_draft'):
                        eligible,lost,protected=(set(observed[k]) for k in ('eligible','lost','protected'))
                        counts_by_id=event['per_request']
                        if (not eligible <= counts_by_id.keys() or not lost <= eligible or not protected <= eligible
                                or any(counts_by_id[k] for k in lost)
                                or any(counts_by_id[k]<1 for k in protected)
                                or lost != {k for k in eligible if not counts_by_id[k]}
                                or root_floor and (lost or protected != eligible)
                                or not root_floor and protected):
                            raise ValueError('Root draft trace differs from actual retained requests')
                    quota=event.get('local_quota')
                    if local_floor and observed:
                        if (quota is None or set(quota) != {'reserved','borrowed'}
                                or any(set(quota[k]) != set(event['per_request']) for k in quota)):
                            raise ValueError('Local quota trace is missing its retained-request evidence')
                        for key,count in event['per_request'].items():
                            r,b=quota['reserved'][key],quota['borrowed'][key]
                            if (type(r) is not int or type(b) is not int or not 0 <= r <= n or b < 0
                                    or r+b != count or b and r != n):
                                raise ValueError('Local quota trace violates reserved or borrowed counts')
                    elif quota is not None:
                        raise ValueError('Local quota trace exists outside a borrowing selection pass')
                    trace_gate=event.get('borrow_gate')
                    if local_floor and observed and gates is not None:
                        if (trace_gate is None or set(trace_gate) != {'remaining','min_score'}
                                or any(set(trace_gate[k]) != set(event['per_request']) for k in trace_gate)
                                or any(type(v) is not int or not 1 <= v < tokens for v in trace_gate['remaining'].values())):
                            raise ValueError('Borrow gate trace is missing current remaining-budget evidence')
                        tail=max(trace_gate['remaining'].values())
                        for key,b in quota['borrowed'].items():
                            score=trace_gate['min_score'][key]
                            if (not b and score is not None or b and (
                                    type(score) not in (int,float) or not math.isfinite(score) or not 0 <= score <= 1
                                    or 'positive' in borrow_mode and score <= 0
                                    or 'lagging' in borrow_mode and trace_gate['remaining'][key] != tail)):
                                raise ValueError('Borrow gate trace contradicts retained candidates or online progress')
                    elif trace_gate is not None:
                        raise ValueError('Borrow gate trace exists outside an instrumented selection pass')
        rows.append(dict(batch=batch, arm=arm, tokens_per_second=rate, speedup=rate/ar_rate,
                         recurrent_forwards=t["recurrent_forwards"], gamma=t["gamma"],
                         rows_per_decode_token=t["loop_rows_per_decoded_token"],
                         discarded_cells_per_decode_token=wasted,
                         planner_fraction=forest["planning_seconds"]/elapsed if forest else None,
                         gpu_uuid=receipt["gpu_uuid"], receipt_sha256=sha256_file(path)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    records = []
    for batch in (1, 64):
        records.extend(audit(args.directory / f"b{batch}.json.gz"))
    terminal = read_json(args.directory / "terminal.json")
    if {r["batch"] for r in terminal} != {1, 64} or any(r["exit_code"] or r["failure"] for r in terminal):
        raise ValueError("Probe supervisor did not exit cleanly")
    with (args.directory / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    write_json(args.directory / "audit.json", dict(
        status="verified", scope="development probes only; no frozen mixed64 SOTA claim",
        arms=len(records), all_outputs_match_shared_ar=True,
        sources={p.name: sha256_file(p) for p in sorted(args.directory.iterdir())
                 if p.name in ("b1.json.gz", "b64.json.gz", "b1.log", "b64.log", "terminal.json")},
    ))


if __name__ == "__main__":
    main()
