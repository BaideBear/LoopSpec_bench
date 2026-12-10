#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python - <<'PY'
import subprocess
from bench.common import ROOT,read_json,write_json
config=read_json(ROOT/'configs/native_matrix.json')
config.update(batch_sizes=[1],repeats=3,measure_latency=True,measure_ar=False,wfd_engine='cuda_graph')
path=ROOT/'configs/latency_ouro.json'
write_json(path,config)
text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
idle=[line.split(',')[0].strip() for line in text.splitlines() if int(line.split(',')[1])<128]
if not idle:raise SystemExit('No idle GPU')
subprocess.run([str(ROOT/'.venvs/tools/bin/python'),'-m','bench.run','--config',str(path),
 '--model-root',str(ROOT/'models'),'--samples',str(ROOT/'data/loopspec_bench/fixed_samples.json'),
 '--output',str(ROOT/'results/latency_ouro_pilot/main'),'--gpus',','.join(idle),'--execute'],check=True)
subprocess.run([str(ROOT/'.venvs/tools/bin/python'),'-m','bench.report',str(ROOT/'results/latency_ouro_pilot/main'),
 '--reference',str(ROOT/'results/a800_20261125/full/reference')],check=True)
subprocess.run([str(ROOT/'.venvs/tools/bin/python'),'scripts/publish_latency_ouro.py'],check=True)
PY
