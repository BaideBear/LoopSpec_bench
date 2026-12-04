"""All frozen-cell audits, restricted to this candidate/source/physical GPU."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
source=HERE.parent/'20261204-huginn-frozen64-d8-historical/summarize.py'
spec=importlib.util.spec_from_file_location('middle12_frozen_panel_auditor',source)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.HERE=HERE
module.CANDIDATE_ALIAS='load_single16_middle12_copy8_quiet_metadata'
module.CANDIDATE_PROSE='同一实时负载策略：≤4请求N16/Q4，5..8请求N12/Q4，>8请求N3/Q0；单分支R8/R16/R24'
module.CHECK_REMAINING_QUEUE=True
module.VERIFY_COSTS=True
module.QUEUE_BATCH_ORDER=(64,32,16,4,2,1)
module.DEPENDENCY_BATCH=8
module.DEPENDENCY_FILE='remaining-dependency-receipt.json'

if __name__=='__main__':
    for path in HERE.glob('b[0-9]*.json.gz'):
        packet=module.unseal(path)
        assert packet['code_commit']=='188c396876ef05730eeef8f74d0099b8b43d94e9'
        assert packet['gpu_uuid']=='GPU-58be08bf-a633-ff91-026d-3b66305e451e'
    module.main()
    path=HERE/'report.html';html=path.read_text()
    html=html.replace('B64成本表含493个shape估计点；后续B32显式借用同组B64活跃数表，缺失原成本SHA保持记录。',
        '每档成本来源与估计点以本候选自己的实际audit.json为准；未完成档位不沿用其他候选成绩。')
    html=html.replace('B64 slot=6部分阶段与GPU7短开发实验并行；',
        '本候选在GPU7执行，GPU6按各轮记录并行运行有限研究任务；')
    path.write_text(html)
