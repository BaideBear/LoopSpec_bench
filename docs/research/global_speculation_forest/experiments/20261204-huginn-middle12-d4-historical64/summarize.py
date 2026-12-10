"""Frozen d4 receipts only; do not borrow the d8 candidate's speed points."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
source = HERE.parent/'20261204-huginn-frozen64-d8-historical/summarize.py'
spec = importlib.util.spec_from_file_location('middle12_d4_panel_auditor', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.HERE = HERE
module.DRAFT = 4
module.CANDIDATE_ALIAS = 'load_single16_middle12_copy8_quiet_metadata'
module.CANDIDATE_PROSE = '统一N16/N12/N3负载策略，Forest本身固定R8/R16/R24；对手草稿标签d4'
module.VERIFY_COSTS = True
module.QUEUE_BATCH_ORDER = (64, 32, 16, 8, 4, 2, 1)
module.QUEUE_GROUP_FIELD = 'completed_groups'
module.DEPENDENCY_BATCH = None


def main():
    paths = list(HERE.glob('b[0-9]*.json.gz'))
    if not paths:
        print('No d4 terminal cells collected; no speedup or SOTA coverage claimed')
        return
    for path in paths:
        packet = module.unseal(path)
        assert packet['code_commit'] == '42cadee0c60ddec7fa4d6b5ec756328befd36f70'
        assert packet['gpu_uuid'] == 'GPU-58be08bf-a633-ff91-026d-3b66305e451e'
        assert packet['plan_sha256'] == 'ab4d6796d281dbfe0206aa89be3ada56b1e5aed6ba84cd0b47f277cf45664ef4'
        assert packet['memory_configuration']['requested_mem_fraction_static'] is None
        assert not packet['memory_configuration']['explicit_override']
    module.main()
    path = HERE/'report.html'
    html = path.read_text().replace(
        'B64成本表含493个shape估计点；后续B32显式借用同组B64活跃数表，缺失原成本SHA保持记录。',
        '成本来源、跨卡差异与估计点按实际audit.json记录；B32如借用B64面，原缺失SHA单独保留。')
    html = html.replace('B64 slot=6部分阶段与GPU7短开发实验并行；',
        '本面板在GPU7执行，GPU6按当时队列并行运行有限真实工作；')
    path.write_text(html)


if __name__ == '__main__': main()
