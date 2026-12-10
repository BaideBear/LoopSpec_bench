"""Explicit cross-model qualification, not reuse of Ouro14 timing results."""
import argparse
from pathlib import Path

from bench.common import project_path
from scripts.run_ouro_mid_controls import run as run_controls
from scripts.run_ouro_unit_margin_controls import profiles_for as unit_profiles


def profiles_for(cell):
    return unit_profiles(cell, model='ouro-2.6b')


def run(args):
    slot = getattr(args, 'slot_arena', False)
    return run_controls(args, profiles_factory=profiles_for, arena_forest='unit_hold_fast',
        role=('observed_frozen_ouro26_slot_arena_screen_not_full64' if slot
              else 'observed_frozen_ouro26_unit_margin_screen_not_full64'),
        kind=('ouro26-frozen-unit-margin-slot-arena-controls-v1' if slot
              else 'ouro26-frozen-unit-margin-controls-v1'),
        scope=('Original Ouro26 d1 historical slot0; common actual-slot arena with original row reserve; B64 original-cost estimates; not full64'
               if slot else 'Original Ouro26 d1 historical slot0 B16/B64; all references; B64 explicit original-cost estimates; not full64'),
        definition_path=Path(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'cohort', 'mixed64-plan', 'plan', 'evidence'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--output', type=project_path, required=True)
    parser.add_argument('--model', choices=('ouro-2.6b',), required=True)
    parser.add_argument('--batch', type=int, choices=(16, 64), required=True)
    parser.add_argument('--gpu', type=int, choices=range(8))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--input-only', action='store_true')
    parser.add_argument('--slot-arena', action='store_true',
        help='Use one common arena sized for the actual original slot0, with original row reserve')
    args = parser.parse_args()
    args.draft = 1
    args.workload = 'historical'
    args.mem_fraction_static = None
    args.allow_ouro26_batch_estimates = args.batch == 64
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
