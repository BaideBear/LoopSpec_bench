"""Verify original B32 inputs fit the existing B64 active-count cost surface, without CUDA."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,tarfile
from bench.common import ROOT,read_json,digest
from bench.recurrent import paired64
from bench.recurrent.forest_costs import comparison_inputs,bind_costs
from bench.recurrent.matrix import CONFIG,sha256_file
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
HERE=Path(__file__).resolve().parent
archive=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
frozen=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
plan=read_json(ROOT/'docs/research/global_speculation_forest/experiments/20261204-mixed64-plan/input-only-plan.json.gz')
matrix=read_json(CONFIG);assert sha256_file(frozen)==ORIGINAL_FROZEN_SHA
results=[]
with TemporaryDirectory(dir=ROOT) as tmp:
 assets=Path(tmp);canonical=assets/matrix['canonical']['path'];canonical.parent.mkdir(parents=True)
 with tarfile.open(archive) as tar:
  manifest=json.load(tar.extractfile('manifest.json'));item,=[x for x in manifest['files'] if x['sha256']==matrix['canonical']['sha256']]
  canonical.write_bytes(tar.extractfile(item['path']).read())
 for draft in (4,8):
  cells={b:next(c for c in plan['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==('huginn-3.5b',draft,'historical',b)) for b in (32,64)}
  records=None
  for batch,cell in cells.items():
   records,cases=paired64.load_cases(matrix,assets,None,'huginn-3.5b','historical',batch)
   slots=paired64.frozen_slots((frozen,ORIGINAL_FROZEN_SHA),matrix,'huginn-3.5b','historical',batch,records,cases)
   assert digest(slots)==digest(cell['samples'])
  values,provenance=comparison_inputs(archive,cells[32],source_cell=cells[64]);before=digest(values)
  pack,transfer=bind_costs(values,values['calibration']['identity'],cells[32],records,128,matrix,plan_sha=ORIGINAL_FROZEN_SHA)
  assert digest(values)==before and transfer['scheduling_costs_approximate']
  checks=0
  for case in cells[32]['samples']:
   requests=[Request(str(i),records[key][0],128) for i,key in enumerate(case)]
   for count in range(1,33):
    for offsets in ((0,)*count,(127,)*count,tuple(i*13%128 for i in range(count))):
     contexts=tuple(len(r.prompt)+delta for r,delta in zip(requests[:count],offsets))
     for cost in pack['costs'].values():
      for width in (3,8):
       assert all(t>0 for t in cost.for_requests(requests)(contexts,width));checks+=1
  results.append(dict(draft=draft,status='input_geometry_verified_not_gpu_timing',lookup_checks=checks,
    requested_groups=len(cells[32]['samples']),provenance=provenance,transfer=transfer))
(HERE/'verification.json').write_text(json.dumps(dict(scope='CPU input/cost geometry only; not a new calibration, GPU qualification or performance result',
 original_frozen_sha256=ORIGINAL_FROZEN_SHA,archive_sha256=sha256_file(archive),results=results),indent=2)+'\n')
print(json.dumps([dict(draft=x['draft'],checks=x['lookup_checks'],missing=x['provenance']['unavailable_original_calibration_sha256']) for x in results]))
