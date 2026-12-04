"""Finite observed-slot screening of relative-gap ranking, not formal64 coverage."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from bench.common import digest, project_path
from bench.recurrent.forest import ForestConfig
from scripts.probe_forest import ARMS
from scripts.run_ouro_mid_controls import run as run_controls

ORDER=('ar','loopcache1','loopfill','packloop','forest','forest_gap','forest_unit','linear_split')


def profiles_for(cell):
    if (cell['model']!='ouro-1.4b' or cell['target_depth']!=4 or cell['draft']!=1
            or cell['workload']!='historical' or cell['batch'] not in (1,16,64)):
        raise ValueError('Gap screen requires original Ouro-1.4B d1 historical B1/B16/B64')
    base=cell['arms']['forest']
    implementation,options,config=ARMS['load_joint16_ouro']
    if (base['implementation']!=implementation or base['alias']!='load_joint16_ouro'
            or digest(asdict(ForestConfig(**base['config'])))!=digest(asdict(ForestConfig(**config)))
            or digest(base['loopfill'])!=digest(options)):
        raise ValueError('Gap comparison must preserve the original load_joint16_ouro control')
    profiles={name:deepcopy(cell['arms'][name]) for name in ORDER[:5]}
    profiles['forest_gap']=dict(deepcopy(base),implementation='forest_gap',alias='gap_joint16_ouro')
    implementation,options,config=deepcopy(ARMS['ouro_readout_unit'])
    profiles['forest_unit']=dict(deepcopy(base),implementation=implementation,alias='ouro_readout_unit',
        loopfill=options,config=config,quiet_window=1,atomic_cycles=False,bulk_execution=None,layout='decode')
    profiles['linear_split']=dict(implementation='ouro_unary_split',alias='ouro_unary_split',quiet_window=1,
        atomic_cycles=False,bulk_execution=None,layout='decode')
    assert tuple(profiles)==ORDER
    return profiles


def run(args):
    return run_controls(args,profiles_factory=profiles_for,arena_forest='forest',
        role='observed_frozen_gap_screen_not_full64',kind='ouro-frozen-gap-controls-v1',
        scope='Original slot0 at B1/B16/B64; relative scores change ranking; selected controls, not all-baseline SOTA',
        definition_path=Path(__file__))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('assets','cohort','mixed64-plan','plan','evidence'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--output',type=project_path,required=True)
    parser.add_argument('--model',choices=('ouro-1.4b',),required=True)
    parser.add_argument('--batch',type=int,choices=(1,16,64),required=True)
    parser.add_argument('--gpu',type=int,choices=range(8))
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--input-only',action='store_true')
    args=parser.parse_args();args.draft=1;args.workload='historical';args.mem_fraction_static=None
    return run(args)


if __name__=='__main__':raise SystemExit(main())
