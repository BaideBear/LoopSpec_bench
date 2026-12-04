"""Verify the independent panel against its original cohort and exact costs."""
import importlib.util,json,tempfile
from pathlib import Path
from scripts.close_forest_cost_archive import close_archive

HERE=Path(__file__).resolve().parent
source=HERE.parent/'20261204-huginn-frozen64-d8-historical/summarize.py'
spec=importlib.util.spec_from_file_location('independent_huginn_frozen_auditor',source)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.HERE=HERE
module.WORKLOAD='independent'
module.CANDIDATE_ALIAS='load_single16_copy8_quiet_metadata'
module.CANDIDATE_PROSE='前一统一策略：活跃数≤8为N16/Q4，>8为N3/Q0；单分支R8/R16/R24'
module.CHECK_REMAINING_QUEUE=False
module.VERIFY_COSTS=True


def main():
    expected={32:'07b66deb1537d09d570bb6b7c63faaf4336155a7',64:'42cadee'}
    for path in HERE.glob('b[0-9]*.json.gz'):
        packet=module.unseal(path);batch=packet['cell']['batch']
        assert batch in expected and packet['code_commit'].startswith(expected[batch])
        assert packet['gpu_uuid']=='GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d'
        if batch==64:
            config=packet['memory_configuration']
            assert config['requested_mem_fraction_static']==config['actual_mem_fraction_static']==.94
            assert config['explicit_override'] and config['common_to_all_arms']
    with tempfile.TemporaryDirectory() as tmp:
        recovered=HERE.parent/'20261204-cost-dependencies/huginn-d8-b32-independent-calibration.json'
        output=Path(tmp)/'closed.tar.gz'
        close_archive(module.ARCHIVE,[recovered],output)
        module.ARCHIVE=output
        module.main()
    audit=module.read_json(HERE/'audit.json')
    rejected=module.read_json(HERE/'b64-original-rejection.json')
    assert rejected['failure']['kind']=='kv_capacity_rejected' and rejected['returncode']==1
    assert module.sha256_file(HERE/'b64-original-rejection.log')==rejected['log_sha256']
    assert 'Compact Huginn KV pool needs 71383572480 bytes, have 70598197928 profiled bytes' in rejected['failure']['signal']
    audit['prior_failures']=[dict(batch=64,source_commit='07b66deb1537d09d570bb6b7c63faaf4336155a7',
        mem_fraction_static=.92,timed_groups=0,phase='model_load',**rejected)]
    retry=module.read_json(HERE/'b64-retry-launch.json')
    assert retry['mem_fraction_static']==.94 and retry['retry_of']['previous_timed_arms']==0
    assert retry['candidate']==module.CANDIDATE_ALIAS
    if not (HERE/'b64.json.gz').exists():
        entry,=[e for e in audit['coverage'] if e['batch']==64]
        entry.update(status='initial_kv_rejected_mem92_retry_mem94_not_terminal',failure=rejected['failure'],
                     timed_groups=0,retry_source_commit=retry['code_commit'])
    else:
        final=module.read_json(HERE/'b64-retry-terminal-matrix.json')
        assert final['stage']=='complete' and final['planned_groups']==final['accepted_groups']==6
        assert len(final['terminal'])==1 and final['terminal'][0]['accepted']
        assert final['terminal'][0]['returncode']==0 and final['terminal'][0]['failure'] is None
        proof=module.read_json(HERE/'b64-retry-full-backup.json')
        assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
        audit['b64_retry_terminal_verified']=True
        audit['explicit_memory_configuration_by_batch']={'64':dict(requested=.94,actual=.94,common_to_all_arms=True)}
    audit['cost_dependencies_revalidated_against_original_receipt_hashes']=True
    audit['scope']='Huginn d8 independent high bands only; B32 nine groups and B64 six groups are planned here; remaining49 not queued'
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    html=(HERE/'report.html').read_text()
    html=html.replace('B64成本表含493个shape估计点；后续B32显式借用同组B64活跃数表，缺失原成本SHA保持记录。',
        'B32精确恢复原引用成本字节，SHA完全一致；成本身份、宽度与覆盖在本次审计中重新绑定核验。B64的估计点与差异以实际收据为准。')
    html=html.replace('B64 slot=6部分阶段与GPU7短开发实验并行；',
        '本面板在GPU6执行，GPU7并行运行不同候选的历史面板，结果不互相代用；')
    note='''<section><h2>B64原始容量拒绝与显式预算重试</h2><p>原0.92预算在model_load阶段触发<strong>kv_capacity_rejected</strong>：需要71383572480bytes，可用70598197928bytes；差785374552bytes。不是CUDA OOM，也没有任何成功计时臂。原信号、日志和备份完整保存。</p><p>重试使用相同B64六组、相同输入、同一候选、同一共同arena及全部对手，只把所有方法共用的静态预算设为0.94。B32不重跑。尚无终态的重试不填0×、不降batch代替，容量与速度分别记录。本目录对应独立面板64次中的15次，其余49次尚未排入本队列。</p><p><a href="b64-original-rejection.json">原始拒绝信号</a> · <a href="b64-original-rejection.log">完整原日志</a> · <a href="b64-retry-launch.json">同batch重试绑定</a> · <a href="initial-full-backup.json">原队列备份回读</a></p></section>'''
    if (HERE/'b64.json.gz').exists():
        note=note.replace('尚无终态的重试不填0×、不降batch代替，容量与速度分别记录。',
            '0.94重试现已完整成功：原六组、66计时臂全部匹配共同AR，无OOM、无中断或重复。原0.92拒绝仍独立保留，不填0×，容量与速度分别记录。B64曲线点的所有方法使用共同0.94预算。')
        note=note.replace('</section>', '<p><a href="b64-retry-full-backup.json">B64成功终态服务器备份回读</a></p></section>')
    (HERE/'report.html').write_text(html.replace('</body>','').replace('</html>',note+'</html>'))
    print(json.dumps(dict(completed_groups=audit['completed_groups'],completed_cells=audit['completed_cells'],prior_failure='kv_capacity_rejected',goal_complete=False)))


if __name__=='__main__':main()
