"""Profile the actual readout operator once, excluding setup and warmup.

This is an NCU driver, not an inference or throughput benchmark. CUDA profiler
range markers exclude random input generation and framework initialization.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('solution', type=Path)
    parser.add_argument('--R', type=int, default=192)
    parser.add_argument('--V', type=int, default=49152)
    parser.add_argument('--D', type=int, default=128)
    parser.add_argument('--dtype_code', type=int, default=0)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--numerics-mode', default='reference')
    parser.add_argument('--artifact-manifest', type=Path,
                        help='Optional profiler ABI placeholder; Python JIT builds are owned by Triton')
    args = parser.parse_args()
    if args.repeat != 1 or args.warmup != 1:
        parser.error('One untimed warmup and one profiled operator execution only')
    torch.cuda.set_device(args.gpu)
    torch.cuda.cudart().cudaProfilerStop()
    spec = importlib.util.spec_from_file_location('readout_under_profile', args.solution)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inputs = module.setup(R=args.R, V=args.V, D=args.D, dtype_code=args.dtype_code, seed=7)['inputs']
    module.run_kernel(**inputs)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    module.run_kernel(**inputs)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print(json.dumps(dict(scope='one_operator_profile_not_model_timing', R=args.R, V=args.V,
                          D=args.D, dtype_code=args.dtype_code,
                          artifact_manifest_supplied=args.artifact_manifest is not None,
                          artifact_manifest_exists=bool(args.artifact_manifest and args.artifact_manifest.exists()))))


if __name__ == '__main__':
    main()
