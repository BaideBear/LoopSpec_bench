"""Original slot0 depth/breadth factors, never a full64 or blind SOTA claim."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from bench.common import digest, project_path
from bench.recurrent.forest import ForestConfig
from scripts.plan_forest_mixed64 import BASELINES
from scripts.probe_forest import ARMS
from scripts.run_ouro_mid_controls import run as run_controls

ORDER = ('ar', *BASELINES, 'forest', 'r12_single', 'r12_all', 'depth_breadth', 'linear_split')


def profiles_for(cell, *, allowed_models=('ouro-1.4b',)):
    if not allowed_models or not set(allowed_models) <= {'ouro-1.4b', 'ouro-2.6b'}:
        raise ValueError('Explicit Ouro model qualification is required')
    if (cell['model'] not in allowed_models or cell['target_depth'] != 4 or cell['draft'] != 1
            or cell['workload'] != 'historical' or cell['batch'] not in (1, 16, 64)):
        raise ValueError('Depth/breadth screen requires original Ouro14 d1 historical B1/B16/B64')
    base = cell['arms']['forest']
    implementation, options, config = ARMS['load_joint16_ouro']
    if (base['alias'] != 'load_joint16_ouro' or base['implementation'] != implementation
            or digest(asdict(ForestConfig(**base['config']))) != digest(asdict(ForestConfig(**config)))
            or digest(base['loopfill']) != digest(options)):
        raise ValueError('Preserve the original load_joint16_ouro control')
    profiles = {name: deepcopy(cell['arms'][name]) for name in ORDER[:11]}
    for name, alias in (('r12_single', 'ouro_depth_r12_single'),
                        ('r12_all', 'ouro_depth_r12_all'),
                        ('depth_breadth', 'ouro_depth_breadth_online')):
        implementation, options, config = deepcopy(ARMS[alias])
        profiles[name] = dict(deepcopy(base), implementation=implementation, alias=alias,
            loopfill=options, config=config, draft_depths=config['readout_depths'])
    profiles['linear_split'] = dict(implementation='ouro_unary_split', alias='ouro_unary_split',
        quiet_window=1, atomic_cycles=False, bulk_execution=None, layout='decode')
    assert tuple(profiles) == ORDER
    return profiles


def run(args):
    return run_controls(args, profiles_factory=profiles_for, arena_forest='depth_breadth',
        role='observed_frozen_depth_breadth_screen_not_full64',
        kind='ouro-frozen-depth-breadth-controls-v1',
        scope='Original slot0 B1/B16/B64; all nine references, depth/breadth factors; not full64',
        definition_path=Path(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'cohort', 'mixed64-plan', 'plan', 'evidence'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--output', type=project_path, required=True)
    parser.add_argument('--model', choices=('ouro-1.4b',), required=True)
    parser.add_argument('--batch', type=int, choices=(1, 16, 64), required=True)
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
