import csv,gzip,json,pathlib,sqlite3,sys
root=pathlib.Path(sys.argv[1]);out={}
for arm in ('loopcache1','shadowcache_zero','shadowcache_global2'):
 p=root/'repo/results/shadow-profile-diagnostic'/arm
 if not (p/'stats_nvtx_sum.csv').is_file():continue
 receipt=json.loads(gzip.decompress((p/'profile.json.gz').read_bytes()))
 assert receipt['role']=='diagnostic_trace_not_timing' and len(receipt['profile']['captured'])==128
 assert all(v['tokens_per_second'] is None and v['speedup'] is None for v in receipt['arms'].values())
 assert receipt['arms'][arm]['status']=='ok'
 with (p/'stats_nvtx_sum.csv').open() as f:
  nvtx={r['Range'].lstrip(':'):dict(total_ms=int(r['Total Time (ns)'])/1e6,instances=int(r['Instances'])) for r in csv.DictReader(f)}
 with (p/'stats_cuda_gpu_kern_sum.csv').open() as f:
  kernels=list(csv.DictReader(f))
 with (p/'stats_cuda_api_sum.csv').open() as f:
  apis=list(csv.DictReader(f))
 data=dict(role='diagnostic_not_timing',captured_cores=128,
  cells=sum(r['cells'] for r in receipt['profile']['captured']),
  readout_rows=sum(r['readout_rows'] for r in receipt['profile']['captured']),
  topk_rows=sum(r['topk_rows'] for r in receipt['profile']['captured']),nvtx_inclusive=nvtx,
  kernel_sum_ms=sum(int(r['Total Time (ns)']) for r in kernels)/1e6,
  top_kernels=[dict(name=r['Name'],ms=int(r['Total Time (ns)'])/1e6,instances=int(r['Instances'])) for r in kernels[:12]],
  top_api=[dict(name=r['Name'],ms=int(r['Total Time (ns)'])/1e6,instances=int(r['Num Calls'])) for r in apis[:12]])
 databases=list(p.glob('*.sqlite'))
 if databases:
  db=sqlite3.connect(databases[0]);ranges=list(db.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL order by start,end'))
  if ranges:
   left,right=ranges[0];union=0
   for start,end in ranges[1:]:
    if start>right:union+=right-left;left,right=start,end
    else:right=max(right,end)
   union+=right-left
   data.update(kernel_union_ms=union/1e6,kernel_span_ms=(ranges[-1][1]-ranges[0][0])/1e6)
 out[arm]=data
(root/'analysis.json').write_text(json.dumps(dict(role='diagnostic_not_timing',arms=out),indent=2)+'\n')
print(json.dumps({k:dict(core=v['captured_cores'],cells=v['cells'],kernel_ms=v['kernel_sum_ms'],phases={n:r for n,r in v['nvtx_inclusive'].items() if n in ('shadow_prepare','shadow_step','loopcache_step','shadow_plan','loopcache_plan','core_pass')}) for k,v in out.items()}))
