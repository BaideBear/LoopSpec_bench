"""Assign only unstarted primary WFD jobs to GPUs whose control queues are finished."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from bench.common import job_digest, read_json, write_json

devices = ['0', '1', '2']
base = root / 'results/a800_20261125'
control = read_json(base / 'full/main/plan.json')
for gpu in devices:
    assigned = control[int(gpu)::4]
    for job in assigned:
        status = Path(job['output']).with_suffix('.status.json')
        if not status.exists() or read_json(status)['status'] != 'ok':
            raise RuntimeError(f'Control queue on GPU {gpu} has not finished')
    memory = int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    if memory > 128:
        raise RuntimeError(f'GPU {gpu} is occupied; do not share it with the dispatcher')

plan = read_json(base / 'full_wfd_torch/main/plan.json')
pending = [job for job in plan if not Path(job['output']).with_suffix('.status.json').exists()]
pending.sort(key=lambda job: (job['batch_size'], job['model'], job['draft_depth']), reverse=True)
queue = Queue()
for job in pending:
    assert job['method'] == 'wfd' and job['wfd_attention'] == 'torch'
    queue.put(job)
write_json(root / 'local/preparation/wfd_dispatch_plan.json', {'gpus':devices,'jobs':pending,
    'selection':'Only jobs without a status at dispatch time; fixed parameters; larger batches scheduled first.'})
print('Pending primary WFD configurations:',[job['id'] for job in pending],flush=True)

def dispatch(gpu):
    while True:
        try: original = queue.get_nowait()
        except Empty: return
        status_path = Path(original['output']).with_suffix('.status.json')
        if status_path.exists():
            print('Original queue already owns:',original['id'],flush=True)
            continue
        job = dict(original, port=32000+int(gpu))
        assert job_digest(job) == original['config_hash']
        path = root / 'local/dispatch' / f"{job['id']}.gpu{gpu}.json"
        write_json(path,job)
        log_path = Path(job['output']).with_suffix(f'.dispatch_gpu{gpu}.worker.log')
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                   HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',BENCH_WORKER_LOG=str(log_path))
        print(f"GPU {gpu}: {job['id']}",flush=True)
        with log_path.open('w') as log:
            try:
                result = subprocess.run([str(root/'.venvs/wfd/bin/python'),'-m','bench.worker','--job',str(path)],
                                        cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
            except subprocess.TimeoutExpired:
                status = read_json(status_path) if status_path.exists() else {'job':job}
                status.update(status='timeout',reason='Dispatched worker exceeded 7200 seconds')
                write_json(status_path,status)
                raise
        if result.returncode:
            raise RuntimeError(f"Worker failed: {job['id']}; inspect {log_path}")

with ThreadPoolExecutor(max_workers=len(devices)) as pool:
    list(pool.map(dispatch,devices))
