"""Publish measured first-token and per-output-token latency, with scopes."""
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json
from bench.common import digest
from bench.report import reference_records
from bench.a800_report import update_section, write_legacy_redirect
from bench.a800_comparison import publish_comparison

source=ROOT/'results/latency_ouro_pilot/main'
summary=read_json(source/'summary.json')
complete=summary['job_status_counts']=={'ok':16}
rows=[r for r in summary['results'] if r.get('ttft_milliseconds') is not None]
audit=None
if complete:
    refs=reference_records(ROOT/'results/a800_20261125/full/reference')
    total=0
    for path in source.glob('*.status.json'):
        status=read_json(path)
        job=status['job']
        assert status['status']=='ok' and job['measure_latency'] and not job['measure_ar']
        records=[json.loads(line) for line in Path(job['output']).read_text().splitlines()]
        expected={(f'{dataset}:{index}',repeat) for dataset in ('gsm8k','math500') for index in range(5) for repeat in range(3)}
        assert len(records)==30 and {(r['sample_id'],r['repeat']) for r in records}==expected
        for r in records:
            assert not r['baseline'] and len(r['token_ids'])==1 and len(r['token_ids'][0])==128
            assert r['model_manifest_sha256']==status['model_identity']['manifest_sha256']
            assert digest(r['input_ids'])==r['input_sha256']
            assert (r['model'],r['sample_id'],r['input_sha256'],r['model_manifest_sha256']) in refs
            assert math.isfinite(r['request_seconds']) and 0 < r['ttft_seconds'] < r['request_seconds']
            assert math.isclose(r['tpot_seconds'],(r['request_seconds']-r['ttft_seconds'])/127,rel_tol=1e-12)
            expected_scope='client_streaming' if r['method'] in ('loopspec','copyloop') else 'engine_first_token'
            assert r['latency_scope']==expected_scope
            if expected_scope=='client_streaming':assert r['stream_events']>1
        total+=len(records)
    assert total==480 and len(rows)==32
    audit={'structural_checks_passed':True,'executed_configs':16,'request_records':total,
           'dataset_result_rows':len(rows),'reference_eligible_rows':sum(r['eligible_for_ranking'] for r in rows),
           'sequence_difference_rows':sum(r['status']=='correctness_failed' for r in rows),
           'batch_size':1,'output_tokens_per_request':128,'samples_per_dataset':5,'repeats':3,
           'ar_measured':False,'prefill':'eager','huginn_measured':False}
destination=ROOT/'docs/benchmarks/latency_ouro_20261125'
destination.mkdir(parents=True,exist_ok=True)
write_json(destination/'summary.json',summary)
if audit:write_json(destination/'audit.json',audit)
csv=(source/'summary.csv').read_text()
(destination/'summary.csv').write_text(csv)
lines=['# Ouro TTFT / TPOT 实测（A800，2026-11-25）','',
       ('两个模型、两种草稿深度的 batch=1 矩阵已结束。' if complete else '阶段性报告：仅下表已完成配置有首 token 实测值，其余配置仍待补齐。'),'',
       'FP16、greedy、每份输出 128 token；GSM8K/MATH-500 各固定原始前 5 题，每题重复 3 次，预热 1 次。所有 prefill 保持 eager；WFD 核心 R 使用新增的真实 CUDA Graph 路径，其他方法保留原生解码实现。','',
       'TTFT 从请求开始到首个已提交 token 可用；TPOT=(完整请求时间−TTFT)/127，排除首 token 之前的时间。每题先取三次测量中位数，再对五题取均值。服务方法按客户端 SSE 接收首 token 计时，进程内方法按 engine 首 token 可用计时，计时层级分开解读。','',
       '本轮测量投机生成路径，未补测 AR；一致性检查依据独立 HF 参考，不使用历史 AR 时间作为当前延迟分母。','',
       'LoopCache 在首 token 之后的请求内 graph 捕获成本计入 TPOT；它不同于旧报告排除捕获时间的 native decode TPOT。未记录首 token 边界的旧数据不补造 TTFT。† 表示完整序列与独立参考或同路径 AR 存在差异，不参与严格速度排名。','',
       '| 模型 | 深度 | 数据集 | 方法 | TTFT（ms） | TPOT（ms/token） | 计时层级 | 校验 |',
       '| --- | ---: | --- | --- | ---: | ---: | --- | --- |']
for r in sorted(rows,key=lambda x:(x['model'],x['draft_depth'],x['dataset'],x['method'])):
    lines.append(f"| {r['model']} | {r['draft_depth']} | {r['dataset']} | {r['method']} | {r['ttft_milliseconds']:.2f} | {r['tpot_milliseconds']:.3f} | {', '.join(r['latency_scope'])} | {'通过' if r['eligible_for_ranking'] else '†'} |")
lines += ['', '[完整 CSV](benchmarks/latency_ouro_20261125/summary.csv)、[汇总/校验信息](benchmarks/latency_ouro_20261125/summary.json) 和 [完整性审计](benchmarks/latency_ouro_20261125/audit.json)。原始记录位于本机 results/latency_ouro_pilot/main，未纳入 Git。Huginn 与 HumanEval 的新测量及严格一致性限制见[统一主表](#comparison)和[扩展审计](#huginn-humaneval)。','']
update_section('latency', '\n'.join(lines))
write_legacy_redirect('latency_ouro_summary.md', 'latency')
publish_comparison()
print(json.dumps({'measured_dataset_rows':len(rows),'complete':complete}))
