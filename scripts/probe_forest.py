"""Development-only, same-card Forest screening. Never exports a SOTA verdict."""
import argparse
from dataclasses import asdict
from pathlib import Path

from bench.common import MODELS, ROOT, digest, git_revision, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm, first_difference, policy_for
from bench.recurrent.forest import ForestConfig
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.runtime import Request, Runtime
from scripts.run_loopfill_node_ablation import create_executor
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, stage_failure


OPTIONS = dict(nodes=16, indexed=True, topk=2, suffix_budget=4, scale=.7, requery=True)
ARMS = {
    "ar": ("ar", None, None),
    "loopspec": ("loopspec", None, None),
    "loopspec_dual": ("loopspec_dual", None, None),
    "loopfill16": ("loopfill", OPTIONS, None),
    "loopfill8": ("loopfill", dict(OPTIONS, nodes=8), None),
    "independent2": ("forest", OPTIONS, asdict(ForestConfig(2, "independent"))),
    "global2": ("forest", OPTIONS, asdict(ForestConfig(2))),
    "global4": ("forest", OPTIONS, asdict(ForestConfig(4))),
    "remaining2": ("forest", OPTIONS, asdict(ForestConfig(2, priority="remaining"))),
    "copyloop": ("copyloop", None, None),
    "wavefront": ("wavefront", None, None),
    "loopcache1": ("loopcache1", None, None),
    "ouro_unary_split": ("ouro_unary_split", None, None),
    "ouro_unary_packed": ("ouro_unary_packed", None, None),
    "shadowcache_zero": ("shadowcache_zero", None, None),
    "shadowcache_global2": ("shadowcache_global2", None, None),
    "shadowcache_local2": ("shadowcache_local2", None, None),
    "chain_suffix0": ("chain_suffix0", None, None),
    "chain_suffix4": ("chain_suffix4", None, None),
    "chain_admit_global3": ("chain_admit_global3", None, None),
    "ambiguity_global3": ("ambiguity_global3", dict(OPTIONS, suffix_budget=0), None),
    "ambiguity_local3": ("ambiguity_local3", dict(OPTIONS, suffix_budget=0), None),
    "ambiguity_zero3": ("ambiguity_zero3", dict(OPTIONS, suffix_budget=0), None),
    "chain_admit_local3": ("chain_admit_local3", None, None),
    "chain_budget_global3": ("chain_budget_global3", None, None),
    "chain_budget_local3": ("chain_budget_local3", None, None),
    "chain_budget_protected_global3": ("chain_budget_protected_global3", None, None),
    "chain_budget_protected_local3": ("chain_budget_protected_local3", None, None),
    "tree16": ("forest", OPTIONS, asdict(ForestConfig(17, layout="tree"))),
    "tree8": ("forest", dict(OPTIONS, nodes=8), asdict(ForestConfig(9, layout="tree"))),
    "all16split": ("forest", OPTIONS, asdict(ForestConfig(17))),
    "all8split": ("forest", dict(OPTIONS, nodes=8), asdict(ForestConfig(9))),
    "global4tree": ("forest", OPTIONS, asdict(ForestConfig(4, layout="tree"))),
    "global8tree": ("forest", OPTIONS, asdict(ForestConfig(8, layout="tree"))),
    "prune8local": ("forest", OPTIONS, asdict(ForestConfig(9, allocation="independent", prune_nodes=8))),
    "prune8global": ("forest", OPTIONS, asdict(ForestConfig(9, prune_nodes=8))),
    "prune4local": ("forest", OPTIONS, asdict(ForestConfig(5, allocation="independent", prune_nodes=4))),
    "prune4global": ("forest", OPTIONS, asdict(ForestConfig(5, prune_nodes=4))),
    "prune8global05": ("forest", OPTIONS, asdict(ForestConfig(9, prune_nodes=8, min_confidence=.05))),
    "prune16local": ("forest", OPTIONS, asdict(ForestConfig(17, allocation="independent", prune_nodes=16))),
    "prune16global": ("forest", OPTIONS, asdict(ForestConfig(17, prune_nodes=16))),
}
for _nodes in (4, 16):
    for _name, _config in {
        "single": dict(branching="single"),
        "margin": dict(branching="margin"),
        "marginlocal": dict(branching="margin", allocation="independent"),
        "wait": dict(wait_top1=.2),
        "joint": dict(branching="margin", wait_top1=.2),
        "late": dict(checkpoints="last"),
        "singlelate": dict(branching="single", checkpoints="last"),
    }.items():
        ARMS[f"generate{_nodes}{_name}"] = (
            "forest", OPTIONS, asdict(ForestConfig(_nodes+1, prune_nodes=_nodes, **_config)),
        )
ARMS["generate4singlelate_nosuffix"] = (
    "forest", dict(OPTIONS, suffix_budget=0),
    asdict(ForestConfig(5, prune_nodes=4, branching="single", checkpoints="last")),
)
for _nodes in (4, 8):
    for _checkpoint in ("all", "last"):
        _phase = "early" if _checkpoint == "all" else "late"
        for _label, _threshold in (("0", 0.0), ("07", .7), ("09", .9)):
            ARMS[f"suffix{_nodes}{_phase}{_label}"] = (
                "forest", OPTIONS, asdict(ForestConfig(_nodes+1, prune_nodes=_nodes, branching="single",
                    checkpoints=_checkpoint, suffix_trigger="draft", suffix_confidence=_threshold)),
            )
        ARMS[f"suffix{_nodes}{_phase}07local"] = (
            "forest", OPTIONS, asdict(ForestConfig(_nodes+1, prune_nodes=_nodes, branching="single", allocation="independent",
                checkpoints=_checkpoint, suffix_trigger="draft", suffix_confidence=.7)),
        )
for _label in ("generate4singlelate_nosuffix", "suffix4early07", "suffix4early07local",
               "suffix4late09", "suffix4late07local"):
    _arm, _options, _cfg = ARMS[_label]
    ARMS[f"{_label}fast"] = (_arm, _options, dict(_cfg, fast_prepare=True))

# Explicitly separate a new readout from feedback pruning and global sharing.
for _label, _depths in (("r12", (1, 2)), ("r123", (1, 2, 3)), ("r8", (8,)), ("r816", (8, 16))):
    for _gate, _threshold, _allocation in (("raw", 0.0, "global"), ("zero", 1e-12, "global"),
                                          ("05", .05, "global"), ("05local", .05, "independent")):
        ARMS[f"feedback4{_label}{_gate}"] = (
            "forest", dict(OPTIONS, suffix_budget=0),
            asdict(ForestConfig(5, prune_nodes=4, branching="single", fast_prepare=True,
                readout_depths=_depths, min_confidence=_threshold, allocation=_allocation)),
        )

for _label in ("feedback4r123zero", "feedback4r816raw"):
    _arm, _options, _cfg = ARMS[_label]
    ARMS[_label + "fastplan"] = (_arm, _options, dict(_cfg, fast_plan=True))

for _depth_label in ("r123", "r816"):
    _arm, _options, _cfg = ARMS[f"feedback4{_depth_label}raw"]
    for _allocation in ("global", "independent"):
        _suffix = "local" if _allocation == "independent" else ""
        ARMS[f"conditional4{_depth_label}08{_suffix}"] = (
            _arm, _options, dict(_cfg, skip_feedback_confidence=.8, allocation=_allocation),
        )

for _depth_label, _depths in (("r123", (1, 2, 3)), ("r816", (8, 16))):
    for _nodes, _allocation in ((4, "global"), (2, "global"), (2, "independent")):
        _label = f"winner{_nodes}{_depth_label}" + ("local" if _allocation == "independent" else "")
        ARMS[_label] = (
            "forest", dict(OPTIONS, suffix_budget=0),
            asdict(ForestConfig(_nodes+1, prune_nodes=_nodes, branching="single", fast_prepare=True,
                readout_depths=_depths, min_confidence=1e-12, allocation=_allocation,
                winner_only_feedback=True)),
        )

SELECTIVE_HEAD_ARMS = set()
for _label in ('feedback4r816raw', 'conditional4r81608', 'conditional4r81608local'):
    SELECTIVE_HEAD_ARMS.add(_label + '_selective')
    ARMS[_label + '_selective'] = ARMS[_label]

# Match the four-cell pipeline implied by T/R = 32/8 (Huginn) or 4/1
# (Ouro), counting the exact root. This is an analytical row-cap control,
# not a calibrated GPU cost model or a claimed optimal width.
for _depth_label in ('r123', 'r816'):
    _arm, _options, _cfg = ARMS[f'feedback4{_depth_label}raw']
    for _allocation in ('global', 'independent'):
        _suffix = 'local' if _allocation == 'independent' else ''
        ARMS[f'feedback3{_depth_label}raw{_suffix}'] = (
            _arm, _options, dict(_cfg, cells_per_request=4, prune_nodes=3, allocation=_allocation),
        )

for _label in ('feedback4r8raw', 'feedback4r816raw', 'feedback3r816raw', 'feedback3r816rawlocal'):
    _arm, _options, _cfg = ARMS[_label]
    ARMS[_label + '_shared'] = (_arm, _options, dict(_cfg, share_readout_cache=True))

for _label in ('feedback3r816raw_shared', 'feedback3r816rawlocal_shared'):
    _arm, _options, _cfg = ARMS[_label]
    ARMS[_label + '_recycle'] = (_arm, _options, dict(_cfg, budget_scope='capacity'))

_arm, _options, _cfg = ARMS['feedback3r816raw_shared']
ARMS['feedback3r816raw_shared_rootfloor'] = (_arm, _options, dict(_cfg, reserve_root_draft=True))

for _label in ('feedback3r816raw_shared', 'feedback3r816rawlocal_shared'):
    _arm, _options, _cfg = ARMS[_label]
    ARMS[_label + '_remaining'] = (_arm, _options, dict(_cfg, residency_priority='remaining'))
    ARMS[_label + '_events'] = (_arm, _options, dict(_cfg, event_accounting=True))
    ARMS[_label + '_events_memory'] = (_arm, _options, dict(_cfg, event_accounting=True, feedback_decay=.5))

_arm, _options, _cfg = ARMS['feedback3r816raw_shared_events_memory']
ARMS['feedback3r816raw_shared_events_memory_rootfloor'] = (_arm, _options, dict(_cfg, reserve_root_draft=True))

_arm, _options, _cfg = ARMS['feedback3r816raw_shared_events']
ARMS['feedback3r816raw_shared_events_borrow'] = (_arm, _options, dict(_cfg, reserve_local_budget=True))
for _mode in ('positive', 'lagging', 'lagging_positive'):
    ARMS['feedback3r816raw_shared_events_borrow_'+_mode] = (
        _arm, _options, dict(_cfg, reserve_local_budget=True, borrow_policy=_mode))

for _suffix in ('', 'local'):
    _base=f'feedback3r816raw{_suffix}_shared_events'
    _arm,_options,_cfg=ARMS[_base]
    ARMS[f'feedback3r81624raw{_suffix}_shared_events'] = (
        _arm,_options,dict(_cfg,readout_depths=(8,16,24)))

# The original low-load factorial used N3/N16 x Q0/Q4. N8/N12 extend the
# observed B8 width controls; these static controls are not an online policy.
LOW_LOAD_COPY_ARMS = []
_arm, _options, _cfg = ARMS['feedback3r81624raw_shared_events']
for _nodes in (3, 8, 12, 16):
    for _suffix_budget in (0, 4):
        _label = f'lowload_n{_nodes}q{_suffix_budget}'
        LOW_LOAD_COPY_ARMS.append(_label)
        ARMS[_label] = (_arm, dict(_options, suffix_budget=_suffix_budget),
                       dict(_cfg, cells_per_request=_nodes+1, prune_nodes=_nodes))

for _label, _floor, _threshold, _q, _allocation in (
    ('load_floor16', 16, None, 0, 'global'),
    ('load_copy2', 0, 2, 4, 'global'),
    ('load_joint16', 16, 2, 4, 'global'),
    ('load_joint16local', 16, 2, 4, 'independent'),
):
    LOW_LOAD_COPY_ARMS.append(_label)
    ARMS[_label] = (_arm, dict(_options, suffix_budget=_q),
                   dict(_cfg, minimum_candidates=_floor, suffix_max_active=_threshold, allocation=_allocation))

# Ouro has four target loops and no Huginn coda timeline to share. Preserve
# the allocation policy while using its model-specific checkpoints; do not
# attach Huginn-only bulk-execution labels to these controls.
for _label in LOW_LOAD_COPY_ARMS:
    _arm, _options, _cfg = ARMS[_label]
    ARMS[_label + '_ouro'] = (_arm, _options,
        dict(_cfg, readout_depths=(1,2,3), share_readout_cache=False))

# Isolate the residual low-batch gap: hold N16/Q4 and shared coda fixed,
# and cross early/late draft checkpoints with single/Top-2 generation.
# These static controls are not a load-dependent routing policy.
LOW_LOAD_DEPTH_ARMS = []
_arm, _options, _cfg = ARMS['lowload_n16q4']
for _label, _depths, _branching in (
    ('lowdepth_lateall', (8,16,24), 'all'),
    ('lowdepth_earlysingle', (4,8), 'single'),
    ('lowdepth_earlyall', (4,8), 'all'),
):
    LOW_LOAD_DEPTH_ARMS.append(_label)
    ARMS[_label] = (_arm, _options, dict(_cfg, readout_depths=_depths, branching=_branching))

POSITIVE_LOAD_ARMS = []
for _base in ('load_joint16','load_joint16local'):
    for _suffix in ('','_ouro'):
        _source = _base + _suffix
        _arm, _options, _cfg = ARMS[_source]
        _label = _base + '_positive' + _suffix
        ARMS[_label] = (_arm, _options, dict(_cfg, min_confidence=1e-12))
        if not _suffix:
            POSITIVE_LOAD_ARMS.append(_label)

ACTIVE_BAND_ARMS = []
_arm, _options, _cfg = ARMS['load_joint16']
ARMS['load_single16_copy8'] = (_arm, _options, dict(_cfg, suffix_max_active=8,
    active_bands=((8,16,'single'),)))
ACTIVE_BAND_ARMS.append('load_single16_copy8')
ARMS['load_single16_middle12_copy8'] = (_arm, _options, dict(_cfg, suffix_max_active=8,
    active_bands=((4,16,'single'),(8,12,'single'))))
ACTIVE_BAND_ARMS.append('load_single16_middle12_copy8')
for _allocation in ('global','independent'):
    _label = 'load_bands16' + ('local' if _allocation=='independent' else '')
    ACTIVE_BAND_ARMS.append(_label)
    ARMS[_label] = (_arm,_options,dict(_cfg,minimum_candidates=0,suffix_max_active=4,
        active_bands=((1,16,'single'),(4,16,'all')),allocation=_allocation))

# Predeclared development hypothesis: maintain more speculative rows while
# the active batch is small, instead of waiting for a drain that homogeneous
# fixed batches may never exhibit. This is not a measured device cost model.
STEADY_BUDGET_ARMS = []
_arm, _options, _cfg = ARMS['load_joint16']
for _allocation in ('global', 'independent'):
    _label = 'steady_rows' + ('local' if _allocation == 'independent' else '')
    STEADY_BUDGET_ARMS.append(_label)
    _candidate = dict(_cfg, minimum_candidates=0, suffix_max_active=8, allocation=_allocation,
                      active_bands=((1,16,'single'),(4,16,'all'),(8,8,'all'),(16,4,'single')))
    ARMS[_label] = (_arm, _options, _candidate)
    ARMS[_label+'_ouro'] = (_arm, _options,
                           dict(_candidate, readout_depths=(1,2,3), share_readout_cache=False))

# New progress-weighted global ranking, with the same confidence and row budget.
LAGGING_ARMS = []
for _suffix in ('', '_ouro'):
    _arm, _options, _cfg = ARMS['load_joint16' + _suffix]
    for _rank in ('lagging', 'lagging_ties'):
        _label = 'load_joint16_' + _rank + _suffix
        ARMS[_label] = (_arm, _options, dict(_cfg, residency_priority=_rank))
        if not _suffix:
            LAGGING_ARMS.append(_label)

ZERO_PAUSE_ARMS = []
for _base in ('load_joint16', 'load_joint16local'):
    for _suffix in ('', '_ouro'):
        _arm, _options, _cfg = ARMS[_base + _suffix]
        _label = _base + '_pausezero' + _suffix
        ARMS[_label] = (_arm, _options, dict(_cfg, pause_zero_min_active=32))
        if not _suffix:
            ZERO_PAUSE_ARMS.append(_label)

# Isolate head gating from shadow retention; use the existing fixed .8 gate.
COMPETITION_PAUSE_ARMS=[]
for _base in ('load_joint16','load_joint16local'):
    for _suffix in ('','_ouro'):
        _arm,_options,_cfg=ARMS[_base+'_pausezero'+_suffix]
        _label=_base+'_pausegap0125'+_suffix
        ARMS[_label]=(_arm,_options,dict(_cfg,pause_competition_margin=.125))
        if not _suffix:COMPETITION_PAUSE_ARMS.append(_label)

CONDITIONAL_LOAD_ARMS = []
for _base in ('load_joint16', 'load_joint16_pausezero'):
    for _suffix in ('', '_ouro'):
        _arm, _options, _cfg = ARMS[_base + _suffix]
        _label = _base + '_conditional08' + _suffix
        ARMS[_label] = (_arm, _options, dict(_cfg, skip_feedback_confidence=.8))
        if not _suffix:
            CONDITIONAL_LOAD_ARMS.append(_label)

TENSOR_STATE_ARMS = set()
for _label in ('wavefront', 'loopfill16', 'loopcache1', 'feedback4r123zero',
               'feedback3r816raw_shared', 'feedback3r816raw_shared_rootfloor', 'feedback3r816rawlocal_shared'):
    TENSOR_STATE_ARMS.add(_label + '_bank')
    ARMS[_label + '_bank'] = ARMS[_label]

FRONTIER_STATE_ARMS = set()
for _label in ('wavefront', 'loopfill16', 'loopcache1', 'feedback4r123zero',
               'feedback3r816raw_shared', 'feedback3r816rawlocal_shared'):
    FRONTIER_STATE_ARMS.add(_label + '_frontier')
    ARMS[_label + '_frontier'] = ARMS[_label]

QUIET_ARMS = set()
for _label in ('ar', 'wavefront', 'loopfill8', 'loopfill16', 'feedback3r816raw_shared_events', 'feedback3r816rawlocal_shared_events',
               'feedback3r816raw_shared_events_borrow',
               'feedback3r816raw_shared_events_borrow_positive',
               'feedback3r816raw_shared_events_borrow_lagging',
               'feedback3r816raw_shared_events_borrow_lagging_positive',
               'feedback3r81624raw_shared_events','feedback3r81624rawlocal_shared_events', *LOW_LOAD_COPY_ARMS, *LOW_LOAD_DEPTH_ARMS, *ACTIVE_BAND_ARMS, *POSITIVE_LOAD_ARMS, *STEADY_BUDGET_ARMS, *LAGGING_ARMS, *ZERO_PAUSE_ARMS, *COMPETITION_PAUSE_ARMS, *CONDITIONAL_LOAD_ARMS):
    QUIET_ARMS.add(_label + '_quiet')
    ARMS[_label + '_quiet'] = ARMS[_label]

BULK_QUIET_ARMS = {}
for _label in ('ar', 'wavefront', 'loopfill8', 'loopfill16', 'feedback3r816raw_shared_events', 'feedback3r816rawlocal_shared_events',
               'feedback3r816raw_shared_events_borrow',
               'feedback3r816raw_shared_events_borrow_positive',
               'feedback3r816raw_shared_events_borrow_lagging',
               'feedback3r816raw_shared_events_borrow_lagging_positive',
               'feedback3r81624raw_shared_events','feedback3r81624rawlocal_shared_events', *LOW_LOAD_COPY_ARMS, *LOW_LOAD_DEPTH_ARMS, *ACTIVE_BAND_ARMS, *POSITIVE_LOAD_ARMS, *STEADY_BUDGET_ARMS, *LAGGING_ARMS, *ZERO_PAUSE_ARMS, *COMPETITION_PAUSE_ARMS, *CONDITIONAL_LOAD_ARMS):
    for _mode in ('serial', 'metadata'):
        _name = _label + '_quiet_' + _mode
        BULK_QUIET_ARMS[_name] = _mode
        QUIET_ARMS.add(_name)
        ARMS[_name] = ARMS[_label]


ATOMIC_CYCLE_ARMS = {}
for _label in ('loopspec', 'loopspec_dual', 'copyloop'):
    for _mode in ('serial', 'metadata'):
        _name = _label + '_cycle_' + _mode
        ATOMIC_CYCLE_ARMS[_name] = _mode
        ARMS[_name] = ARMS[_label]

# Separate gather cost from a one-checkpoint incumbent hold. These controls
# retain the existing global budget, suffix rules, and Ouro readout depths.
for _base in ('load_joint16_ouro',):
    _arm, _options, _cfg = ARMS[_base]
    for _variant, _margin in (('gather', None), ('hold0125', .125)):
        _label = _base + '_incumbent_' + _variant
        ARMS[_label] = (_arm, _options, dict(_cfg, incumbent_compare=True, incumbent_margin=_margin))

# Isolate exclusivity and move its margin decision before the next forward.
# No suffix branches in this mechanism experiment; all controls share that
# choice. The early comparison must see an actual first-loop execution before
# it can hold a branch, and complete target verification is unchanged.
_arm, _options, _cfg = ARMS['load_joint16_ouro']
_options = dict(_options, suffix_budget=0)
ARMS['ouro_exclusive_stock'] = (_arm, _options, _cfg)
_cfg = dict(_cfg, winner_only_feedback=True, min_confidence=1e-12)
ARMS['ouro_exclusive'] = (_arm, _options, _cfg)
for _variant, _margin in (('gather', None), ('hold0125', .125)):
    ARMS['ouro_exclusive_' + _variant] = (_arm, _options,
        dict(_cfg, incumbent_compare=True, incumbent_margin=_margin, incumbent_min_completed=0))

_cfg = dict(_cfg, min_confidence=1e-300, minimum_candidates=0, suffix_max_active=None)
ARMS['ouro_readout_top2'] = (_arm, _options, _cfg)
ARMS['ouro_readout_argmax'] = (_arm, _options, dict(_cfg, argmax_winner=True))
ARMS['ouro_readout_unit'] = (_arm, _options, dict(_cfg, argmax_winner=True, unit_winner_scores=True))
ARMS['ouro_readout_unit_fast'] = (_arm, _options,
    dict(ARMS['ouro_readout_unit'][2], fast_plan=True))
for _fast in (False, True):
    ARMS['ouro_readout_unit_hold0125'+('_fast' if _fast else '')] = (
        _arm, _options, dict(ARMS['ouro_readout_unit'][2], incumbent_compare=True,
            incumbent_margin=.125, incumbent_min_completed=0, fast_plan=_fast))

# Explicit research factor: physical R3 omission, Top-2 breadth, then an online
# low-load R1/R2 / N16 / Top-2 rule with the original high-load fallback.
_arm, _options, _cfg = ARMS['load_joint16_ouro']
ARMS['ouro_depth_r12_single'] = (_arm, dict(_options), dict(_cfg, readout_depths=(1, 2)))
ARMS['ouro_depth_r12_all'] = (_arm, dict(_options), dict(_cfg, readout_depths=(1, 2), branching='all'))
ARMS['ouro_depth_breadth_online'] = (_arm, dict(_options), dict(_cfg,
    readout_bands=((2, (1, 2)),), active_bands=((2, 16, 'all'),)))

for _base,_gap_alias in (('load_joint16_ouro','gap_joint16_ouro'),
                         ('load_single16_middle12_copy8_quiet_metadata','gap_middle12_quiet_metadata')):
    _,_gap_options,_gap_config=ARMS[_base]
    ARMS[_gap_alias]=('forest_gap',dict(_gap_options),dict(_gap_config))
    if not _gap_alias.endswith('_ouro'):
        QUIET_ARMS.add(_gap_alias);BULK_QUIET_ARMS[_gap_alias]='metadata'

# Research-only causal feedback controls. Keep the current proposal/readout
# configuration and distinguish feedback sharing from candidate allocation.
for _base,_suffix in (('load_single16_middle12_copy8_quiet_metadata',''),
                      ('load_joint16_ouro','_ouro')):
    _,_feedback_options,_feedback_config=ARMS[_base]
    for _scope in ('raw','shared','request'):
        _label='target_feedback_'+_scope+_suffix
        ARMS[_label]=('forest_feedback_'+_scope,dict(_feedback_options),dict(_feedback_config))
        if not _suffix:
            QUIET_ARMS.add(_label)
            BULK_QUIET_ARMS[_label]='metadata'
    _label='target_feedback_shared_equal'+_suffix
    ARMS[_label]=('forest_feedback_shared',dict(_feedback_options),dict(_feedback_config,allocation='independent'))
    if not _suffix:
        QUIET_ARMS.add(_label)
        BULK_QUIET_ARMS[_label]='metadata'


def probe_depths(model, arms):
    """Allocate all requested coda timelines before timing any arm."""
    depth = 32 if model == "huginn-3.5b" else 4
    if depth != 4 and any(ARMS[label][0].startswith('shadowcache_') for label in arms):
        raise ValueError('Shadow cache currently qualifies only Ouro')
    if depth != 4 and any(ARMS[label][0].startswith(('chain_suffix','chain_budget','chain_admit')) for label in arms):
        raise ValueError('Narrow suffix chain currently qualifies only Ouro')
    depths = {4, 8} if depth == 32 else {1, 2}
    if any(ARMS[label][0].startswith(('ambiguity_', 'ouro_unary_')) for label in arms):
        if depth != 4: raise ValueError('Ambiguity and unary controls require Ouro T4')
        depths.add(3)
    if depth == 32 and any(ARMS[label][0] == 'loopspec_dual' for label in arms):
        depths.add(16)
    for label in arms:
        if label.startswith(('ouro_exclusive', 'ouro_readout', 'ouro_depth')) and depth != 4:
            raise ValueError('Exclusive branch controls require Ouro T4')
        if cfg := ARMS[label][2]:
            if cfg.get('readout_bands') and depth != 4:
                raise ValueError('Readout bands currently qualify only Ouro T4')
        if label.endswith('_ouro') and depth != 4:
            raise ValueError('Ouro load-control aliases require a four-loop target')
        cfg = ARMS[label][2]
        if cfg and cfg.get('incumbent_compare') and depth != 4:
            raise ValueError('Incumbent comparison controls require Ouro T4')
        if cfg and cfg.get("readout_depths") is not None:
            requested = cfg["readout_depths"]
            if any(d >= depth for d in requested):
                raise ValueError("Probe checkpoint is outside this model's target depth")
            depths.update(requested)
    return depth, tuple(sorted(depths))


def baseline_draft(model, requested):
    choices = (4, 8) if model == "huginn-3.5b" else (1, 2)
    if requested is not None and requested not in choices:
        raise ValueError("The baseline draft must be a frozen model-specific depth")
    return choices[0] if requested is None else requested


def probe_row_capacity(depth, draft, arms):
    # Dual LoopSpec at T/R=8 has a 54-row bound, above the prior Forest arena.
    request = Request('arena-bound', (0,), 1)
    bounds = [policy_for(ARMS[label][0], draft, depth=depth)(request).max_rows
              for label in arms if ARMS[label][0] in ('loopspec', 'loopspec_dual', 'copyloop')]
    bounds.extend(max(cfg['cells_per_request'], cfg.get('minimum_candidates', 0)+1,
                      *(b[1]+1 for b in cfg.get('active_bands',())))
                  for label in arms if (cfg := ARMS[label][2]))
    return max(49, *bounds) if bounds else 49


def run(args):
    readout_arm_runs(args.arms,getattr(args,'compare_fused_readout',False))
    import torch
    from transformers import AutoTokenizer

    if not args.inputs.is_file() or args.output.exists():
        raise ValueError("Development prompts must exist and output must be new")
    prompts = read_json(args.inputs)
    if prompts["role"] != "development_only" or not prompts["prompts"]:
        raise ValueError("Use an explicitly separate development cohort")
    model = args.assets / "models" / MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    encoded = [tuple(tokenizer.encode(text, add_special_tokens=True)) for text in prompts["prompts"]]
    config = read_json(CONFIG)
    evaluation_hashes = set()
    for path in (args.assets / config["canonical"]["path"], args.cohort):
        for row in read_json(path)["records"]:
            evaluation_hashes.add(row["input_sha256_by_model"][args.model])
    if any(digest(ids) in evaluation_hashes for ids in encoded):
        raise ValueError("Development prompt overlaps a frozen evaluation input")
    requests = [Request(f"development/{i}", encoded[i % len(encoded)], args.tokens) for i in range(args.batch)]
    huginn = args.model == "huginn-3.5b"
    depth, drafts = probe_depths(args.model, args.arms)
    draft = baseline_draft(args.model, args.draft)
    rows = args.batch * probe_row_capacity(depth, draft, args.arms)
    capacity = sum(len(r.prompt) + args.tokens for r in requests) + rows
    cell = dict(model=args.model, workload="independent", batch=args.batch, target_depth=depth,
                draft_depths=drafts, share_prompt_kv=False)
    arena = dict(rows=rows, logical_slots=capacity, kv_bytes=None)
    args.recover_kv_capacity = False
    with lease_directory(args.output.parent / (args.output.stem + ".lease")), \
            lease_idle_gpu(args.gpu, wait_seconds=60) as (gpu, _):
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != gpu.removeprefix("GPU-"):
            raise ValueError("Probe requires one leased physical GPU")
        packet = dict(kind="forest-development-probe-v1", status="running", model=args.model,
                      batch=args.batch, tokens=args.tokens, role="development_only_not_mixed64",
                      baseline_draft_depth=draft,
                      allocated_draft_depths=drafts,
                      gpu_uuid=gpu, code_commit=git_revision(ROOT), inputs_sha256=sha256_file(args.inputs),
                      sources={str(path): sha256_file(ROOT / path) for path in (
                          "bench/recurrent/forest.py", "bench/recurrent/benchmark.py", "scripts/probe_forest.py",
                          "bench/recurrent/ambiguity.py",
                          "bench/recurrent/unary.py",
                          "bench/recurrent/target_feedback.py",
                          "bench/recurrent/readout_gap.py",
                          "bench/recurrent/packloop.py",
                          "bench/recurrent/ouro.py", "bench/readout_probe/fused_chunked.py",
                          "bench/recurrent/readout_fused.py",
                          "bench/recurrent/runtime.py", "bench/recurrent/forest_layout.py",
                          "bench/recurrent/loopcache.py", "bench/recurrent/shadowcache.py",
                          "bench/recurrent/narrow_chain.py",
                          "bench/recurrent/narrow_budget.py",
                          "bench/recurrent/narrow_admission.py",
                          "bench/recurrent/quiet.py", "bench/recurrent/wavefront.py", "bench/recurrent/loopspec.py",
                          "bench/recurrent/copyloop.py",
                          "bench/recurrent/policies.py", "bench/recurrent/suffix.py",
                          "bench/recurrent/sglang_compat.py", "bench/recurrent/sglang_native_packloop.py",
                          "bench/recurrent/sglang_huginn.py", "bench/recurrent/sglang_ouro.py",
                          "bench/recurrent/sglang_state_bank.py",
                          "bench/recurrent/sglang_frontier_state.py",
                          "bench/recurrent/sglang_selective_logits.py",
                          "bench/recurrent/sglang_native_packloop_kernel.py")},
                      model_manifest_sha256=read_json(model / "benchmark_manifest.json")["manifest_sha256"],
                      input_ids=[list(r.prompt) for r in requests],
                      order=args.arms, arena=arena, stage="load", arms={})
        write_json(args.output, packet)
        print("Forest stage: load", flush=True)
        executor = create_executor(args, dict(context=2048, seed=paired64.SEED), cell, arena)
        if not huginn and set(args.arms) & (BULK_QUIET_ARMS.keys() | ATOMIC_CYCLE_ARMS.keys()):
            raise ValueError('Bulk quiet execution is currently a Huginn-only development control')
        if set(args.arms) & SELECTIVE_HEAD_ARMS:
            if not huginn:
                raise ValueError('Selective coda logits are a Huginn development control')
            executor.bridge.install_selective_logits()
        references = None
        compare_fused = getattr(args, 'compare_fused_readout', False)
        packet['canonical_free_slots'] = bool(getattr(args, 'canonical_free_slots', False))
        packet['readout_comparison'] = compare_fused
        packet['requested_arms'] = list(args.arms)
        arm_runs = readout_arm_runs(args.arms, compare_fused)
        packet['order'] = [result_label for _, _, result_label in arm_runs]
        for label, readout_mode, result_label in arm_runs:
            readout_work = dict(calls=0, rows=0)
            if readout_mode == 'fused':
                from bench.recurrent.readout_fused import normalized_top2
                def counted_top2(logits, indices):
                    readout_work['calls'] += 1
                    readout_work['rows'] += len(indices)
                    return normalized_top2(logits, indices)
                executor.draft_top2 = counted_top2
            else:
                executor.draft_top2 = None
            runtime = Runtime(executor, args.batch, rows, quiet_window=8 if label in QUIET_ARMS else 1,
                              atomic_cycles=label in ATOMIC_CYCLE_ARMS)
            arm, options, forest = ARMS[label]
            if huginn:
                executor.use_quiet_execution(None)
            executor.use_frontier_state_cache(False)
            executor.use_tensor_state_bank(label in TENSOR_STATE_ARMS)
            executor.use_frontier_state_cache(label in FRONTIER_STATE_ARMS)
            if huginn:
                executor.selective_logits = label in SELECTIVE_HEAD_ARMS
                executor.use_quiet_execution(BULK_QUIET_ARMS.get(label, ATOMIC_CYCLE_ARMS.get(label)))
            packet["stage"] = f"warmup/{result_label}"
            write_json(args.output, packet)
            print(f"Forest stage: warmup {result_label}", flush=True)
            warm = [Request(f"warmup/{i}", r.prompt, 4) for i, r in enumerate(requests)]
            run_arm(runtime, warm, arm, draft, loopfill=options, forest=forest, target_depth=depth)
            print(f"Forest stage: measure {result_label}", flush=True)
            packet["stage"] = f"measure/{result_label}"
            write_json(args.output, packet)
            readout_work.update(calls=0, rows=0)
            before_readout = dict(getattr(executor, 'readout_work', {}))
            before_state = executor.tensor_state_snapshot()
            before_frontier = executor.frontier_state_snapshot()
            before_quiet = executor.quiet_execution_snapshot() if huginn else None
            placement = canonical_free_slot_placement(executor) if getattr(args, 'canonical_free_slots', False) else None
            stats, sequences = measure_fixed_arm(
                runtime, requests, None, arm, draft, torch.cuda.synchronize,
                torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats,
                loopfill=options, forest=forest, target_depth=depth, require_full_batch=True,
                formal=True, shared_ar_only=True,
            )
            if label == "ar":
                references = sequences
            differences = [first_difference(a, b) for a, b in zip(sequences, references, strict=True)]
            good = all(d is None for d in differences)
            speed = stats["output_tokens"] / stats["batch_seconds"]
            ratio = (speed / packet["arms"]["ar"]["tokens_per_second"]) if label != "ar" else 1.0
            packet["arms"][result_label] = dict(status="ok" if good else "mismatch", timing=stats,
                                        tokens_per_second=speed, speedup=ratio if good else None,
                                        first_differences=differences,
                                        sequences=sequences if label == "ar" or not good else None,
                                        draft_readout=dict(backend=readout_mode, **readout_work))
            if placement is not None:
                packet['arms'][result_label]['allocator_placement'] = placement
            if before_readout:
                packet['arms'][result_label]['physical_readout'] = dict(
                    selective_vocabulary_head=executor.selective_logits,
                    **{k: executor.readout_work[k] - v for k, v in before_readout.items()})
            after_state = executor.tensor_state_snapshot()
            packet['arms'][result_label]['physical_state'] = dict(
                enabled=after_state['enabled'], allocated_bytes=after_state['allocated_bytes'],
                **{k: after_state[k]-before_state[k] for k in before_state if k.endswith(('_stored','_gathered'))})
            after_frontier = executor.frontier_state_snapshot()
            packet['arms'][result_label]['frontier_state'] = dict(enabled=after_frontier['enabled'],
                **{k:after_frontier[k]-before_frontier[k] for k in before_frontier if k != 'enabled'})
            if before_quiet is not None:
                after_quiet = executor.quiet_execution_snapshot()
                packet['arms'][result_label]['quiet_execution'] = dict(mode=after_quiet['mode'],
                    **{k:after_quiet[k]-before_quiet[k] for k in before_quiet if k != 'mode'})
            write_json(args.output, packet)
            print(f"{result_label}: {speed:.3f} token/s, speedup={ratio:.4f}, exact={good}, "
                  f"rows/token={stats['loop_rows_per_decoded_token']:.3f}", flush=True)
        packet["status"], packet["stage"] = "complete", "complete"
        write_json(args.output, packet)



def canonical_free_slot_placement(executor):
    """Normalize logical placement only after every warm request has closed."""
    if (executor.sequences or getattr(executor, '_prompt_leases', None)
            or getattr(executor, 'request_coda_groups', None)):
        raise ValueError('Cannot reset KV placement while request state is live')
    capacity=executor.capacity
    if type(capacity) is not int or capacity<1:
        raise ValueError('Cannot reset an invalid KV capacity')
    canonical=list(range(capacity-1,-1,-1))
    if (not isinstance(executor.free,list) or len(executor.free)!=capacity
            or set(executor.free)!=set(canonical)):
        raise ValueError('Cannot reset incomplete or duplicated KV free slots')
    before=digest(executor.free)
    executor.free[:]=canonical
    return dict(protocol='logical-kv-free-slots-after-warmup-v1',slots=capacity,
                before_sha256=before,after_sha256=digest(executor.free),no_live_requests=True)


def readout_arm_runs(labels, compare_fused):
    """Pair only methods that actually request Top-2; share all other arms."""
    if compare_fused and any(ARMS[label][0]=='forest_gap' for label in labels):
        raise ValueError('Relative-gap scoring cannot be relabeled as a legacy/fused-equivalent comparison')
    runs=[]
    for label in labels:
        options=ARMS[label][1]
        modes=('legacy','fused') if compare_fused and options and options.get('topk')==2 else ('legacy',)
        runs.extend((label,mode,f'{label}/{mode}' if len(modes)==2 else label) for mode in modes)
    return runs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--huginn-backend-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=range(8), required=True,
                        help="Explicitly authorized card; admission still requires idle state and a UUID lease")
    parser.add_argument("--model", choices=tuple(MODELS), default="ouro-1.4b")
    parser.add_argument("--draft", type=int, choices=(1, 2, 4, 8),
                        help="Baseline draft depth; Forest/LoopFill report their own checkpoints")
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16, 32, 64), required=True)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--canonical-free-slots", action="store_true",
                        help="Normalize initial logical KV placement after warmup, outside arm timing")
    parser.add_argument("--compare-fused-readout", action="store_true",
                        help="One shared AR, then legacy/fused pairs for every requested method")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    args = parser.parse_args()
    if args.arms[0] != "ar" or len(set(args.arms)) != len(args.arms) or args.tokens < 2:
        parser.error("Require unique arms, AR first, and at least two output tokens")
    existed = args.output.exists()
    try:
        run(args)
    except Exception:
        import traceback

        if not existed and args.output.exists():
            failure_log = args.output.with_suffix(".failure.txt")
            failure_log.write_text(traceback.format_exc())
            packet = read_json(args.output)
            packet.update(status="failed", failure=stage_failure(failure_log, 0, 1))
            write_json(args.output, packet)
        raise


if __name__ == "__main__":
    main()
