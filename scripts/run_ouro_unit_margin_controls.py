"""Two original high-batch slots: structural argmax, exact margin, host fast path."""
import argparse
from copy import deepcopy
from pathlib import Path

from bench.common import project_path
from scripts.plan_forest_mixed64 import BASELINES
from scripts.probe_forest import ARMS
from scripts.run_ouro_depth_breadth_controls import profiles_for as original_profiles
from scripts.run_ouro_mid_controls import run as run_controls

ORDER = ('ar', *BASELINES, 'forest_unit', 'forest_unit_fast',
         'unit_hold', 'unit_hold_fast', 'linear_split')


def profiles_for(cell, *, model='ouro-1.4b'):
    if cell['batch'] not in (16, 64):
        raise ValueError('Unit margin screen qualifies only original B16/B64 slots')
    original = original_profiles(cell, allowed_models=(model,))
    profiles = {name: deepcopy(original[name]) for name in ORDER[:10]}
    for name, alias in (('forest_unit', 'ouro_readout_unit'),
                        ('forest_unit_fast', 'ouro_readout_unit_fast'),
                        ('unit_hold', 'ouro_readout_unit_hold0125'),
                        ('unit_hold_fast', 'ouro_readout_unit_hold0125_fast')):
        implementation, options, config = deepcopy(ARMS[alias])
        profiles[name] = dict(deepcopy(original['forest']), implementation=implementation,
            alias=alias, loopfill=options, config=config, draft_depths=(1, 2, 3))
    profiles['linear_split'] = deepcopy(original['linear_split'])
    assert tuple(profiles) == ORDER
    return profiles


def run(args):
    return run_controls(args, profiles_factory=profiles_for, arena_forest='unit_hold_fast',
        role='observed_frozen_unit_margin_screen_not_full64',
        kind='ouro-frozen-unit-margin-controls-v1',
        scope='Original slot0 B16/B64; all nine references; exact margin and structural fast controls; not full64',
        definition_path=Path(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'cohort', 'mixed64-plan', 'plan', 'evidence'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--output', type=project_path, required=True)
    parser.add_argument('--model', choices=('ouro-1.4b',), required=True)
    parser.add_argument('--batch', type=int, choices=(16, 64), required=True)
    parser.add_argument('--gpu', type=int, choices=range(8))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--input-only', action='store_true')
    args = parser.parse_args()
    args.draft = 1
    args.workload = 'historical'
    args.mem_fraction_static = None
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
