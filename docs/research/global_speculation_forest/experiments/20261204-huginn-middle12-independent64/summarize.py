"""Same middle12 candidate, original independent cohort, exact existing costs."""
import importlib.util
from pathlib import Path
import tempfile

from scripts.close_forest_cost_archive import close_archive

HERE = Path(__file__).resolve().parent
source = HERE.parent/'20261204-huginn-frozen64-d8-historical/summarize.py'
spec = importlib.util.spec_from_file_location('middle12_independent_panel_auditor', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.HERE = HERE
module.WORKLOAD = 'independent'
module.CANDIDATE_ALIAS = 'load_single16_middle12_copy8_quiet_metadata'
module.CANDIDATE_PROSE = '统一N16/N12/N3负载策略，单分支R8/R16/R24；独立原输入面板'
module.VERIFY_COSTS = True
module.QUEUE_BATCH_ORDER = (64, 32, 16, 8, 4, 2, 1)
module.QUEUE_GROUP_FIELD = 'completed_groups'
module.DEPENDENCY_BATCH = None


def main():
    paths = list(HERE.glob('b[0-9]*.json.gz'))
    if not paths:
        print('No middle12 independent terminal cells collected; no speedup claimed')
        return
    for path in paths:
        p = module.unseal(path)
        assert p['code_commit'] == '42cadee0c60ddec7fa4d6b5ec756328befd36f70'
        assert p['gpu_uuid'] == 'GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d'
        assert p['plan_sha256'] == 'ab4d6796d281dbfe0206aa89be3ada56b1e5aed6ba84cd0b47f277cf45664ef4'
        m = p['memory_configuration']
        assert m['common_to_all_arms']
        if p['cell']['batch'] == 64:
            assert m['requested_mem_fraction_static'] == m['actual_mem_fraction_static'] == .94
            assert m['explicit_override']
        else:
            assert m['requested_mem_fraction_static'] is None and not m['explicit_override']
    with tempfile.TemporaryDirectory() as tmp:
        recovered = HERE.parent/'20261204-cost-dependencies/huginn-d8-b32-independent-calibration.json'
        output = Path(tmp)/'closed.tar.gz'
        close_archive(module.ARCHIVE, [recovered], output)
        module.ARCHIVE = output
        module.main()
    path = HERE/'report.html'
    html = path.read_text().replace(
        'B64成本表含493个shape估计点；后续B32显式借用同组B64活跃数表，缺失原成本SHA保持记录。',
        '原成本依赖按原收据SHA重新绑定；B64共同内存预算为0.94，其他档位默认，实际来源与近似按audit.json披露。')
    html = html.replace('B64 slot=6部分阶段与GPU7短开发实验并行；',
        '本面板在GPU6执行，GPU7按当时队列并行运行有限真实工作；')
    path.write_text(html)


if __name__ == '__main__': main()
