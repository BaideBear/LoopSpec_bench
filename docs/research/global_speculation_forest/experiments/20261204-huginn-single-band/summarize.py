"""Reuse all frozen-cell audits, requiring this one coherent candidate only."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
source=HERE.parent/'20261204-huginn-frozen64-d8-historical/summarize.py'
spec=importlib.util.spec_from_file_location('frozen_huginn_panel_auditor',source)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.HERE=HERE
module.CANDIDATE_ALIAS='load_single16_copy8_quiet_metadata'
module.CANDIDATE_PROSE='单一实时负载策略：活跃数≤8为N16/Q4，>8为N3/Q0；单分支R8/R16/R24'
module.CHECK_REMAINING_QUEUE=False

if __name__=='__main__':
    for path in HERE.glob('b[0-9]*.json.gz'):
        packet=module.unseal(path)
        assert packet['code_commit']=='b597284b510f59ee7f4548182b2041477a9c0f7d'
        assert packet['gpu_uuid']=='GPU-58be08bf-a633-ff91-026d-3b66305e451e'
    if all((HERE/f'b{b}.json.gz').exists() for b in (1,2,4,8,16,32,64)):
        terminal=module.read_json(HERE/'remaining-terminal.json')
        dependency=module.read_json(HERE/'remaining-dependency.json')
        proof=module.read_json(HERE/'remaining-full-backup.json')
        assert terminal['stage']=='complete' and terminal['combined_panel_groups']==64
        assert [r['batch'] for r in terminal['terminal']]==[8,2,1,16,32,64]
        assert sum(r['groups'] for r in terminal['terminal'])==55
        assert all(r['returncode']==0 and r['complete'] for r in terminal['terminal'])
        assert dependency['batch']==4 and dependency['completed_groups']==9
        assert dependency['sha256']==module.sha256_file(HERE/'b4.json.gz')
        assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
    module.main()
    path=HERE/'report.html';html=path.read_text()
    html=html.replace('B64成本表含493个shape估计点；后续B32显式借用同组B64活跃数表，缺失原成本SHA保持记录。',
        '成本估计点和借用范围以本候选各档audit.json的实际绑定为准，未完成档位不沿用旧候选成绩。')
    html=html.replace('B64 slot=6部分阶段与GPU7短开发实验并行；',
        '本候选在GPU7执行，部分时段GPU6并行运行独立Ouro准入开发实验；')
    path.write_text(html)
