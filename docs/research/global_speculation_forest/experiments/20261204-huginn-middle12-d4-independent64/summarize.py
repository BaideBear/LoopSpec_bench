"""Audit the original d4 independent quota without mixing earlier panels."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
source = HERE.parent/'20261204-huginn-frozen64-d8-historical/summarize.py'
spec = importlib.util.spec_from_file_location('middle12_d4_independent_auditor',source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.HERE = HERE
module.DRAFT = 4
module.WORKLOAD = 'independent'
module.CANDIDATE_ALIAS = 'load_single16_middle12_copy8_quiet_metadata'
module.CANDIDATE_PROSE = '统一N16/N12/N3负载策略，Forest保持R8/R16/R24；独立面板、对手草稿标签d4'
module.VERIFY_COSTS = True
module.QUEUE_BATCH_ORDER = (64,32,16,8,4,2,1)
module.QUEUE_GROUP_FIELD = 'completed_groups'
module.DEPENDENCY_BATCH = None


def main():
    paths = list(HERE.glob('b[0-9]*.json.gz'))
    if not paths:
        print('No d4 independent terminal receipts collected; no speedup or SOTA claimed')
        return
    launch = module.read_json(HERE/'launch.json')
    for path in paths:
        packet = module.unseal(path)
        assert packet['code_commit'] == launch['code_commit'] == 'a8bccbfc651db71c1f412b8dcad566a2867a8e79'
        assert packet['gpu_uuid'] == launch['gpu_uuid'] == 'GPU-58be08bf-a633-ff91-026d-3b66305e451e'
        assert packet['plan_sha256'] == launch['candidate_plan_sha256'] == 'ef2a3bdf6643aeb6a33714c059726506764672623796cde9a1d874c38020dd27'
        memory = packet['memory_configuration']
        assert memory['common_to_all_arms']
        if packet['cell']['batch'] == 64:
            assert memory['requested_mem_fraction_static'] == memory['actual_mem_fraction_static'] == .94
            assert memory['explicit_override']
        else:
            assert memory['requested_mem_fraction_static'] is None and not memory['explicit_override']
    module.main()
    path = HERE/'report.html'
    html = path.read_text().replace(
        'B64成本表含493个shape估计点；后续B32显式借用同组B64活跃数表，缺失原成本SHA保持记录。',
        'B32显式复用完整B64注意力成本面，并保留B32原width；全部活跃子集和解码进度的覆盖重新验证，原缺失SHA单独记录。B64各臂共同预算0.94。')
    path.write_text(html.replace('B64 slot=6部分阶段与GPU7短开发实验并行；',
        '本面板在GPU7运行，GPU6按当时队列并行执行有限真实工作；'))


if __name__=='__main__': main()
