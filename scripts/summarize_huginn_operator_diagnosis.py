"""Audit the operator-isolation experiments and publish their bounded findings."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json

BASE=ROOT/'results/huginn_operator_diagnosis_20261127'
DEST=ROOT/'docs/benchmarks/huginn_native_ar_20261127/operator_diagnosis.json'


def compact(value):
    if isinstance(value,dict):return {k:compact(v) for k,v in value.items() if k not in ('token_ids','baseline_tokens')}
    if isinstance(value,list):return [compact(v) for v in value]
    return value


def collect():
    sources={}
    def get(relative):
        path=BASE/relative
        sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        return read_json(path)
    shapes={mode:compact(get(f'wfd_shapes/{mode}/summary.json')) for mode in ('native','linear','coda','both','norm','tokenwise')}
    for mode in ('native','linear','coda','both'):
        assert len(shapes[mode]['comparisons'])==6
    assert all(r['original_spec_reproduced'] for r in shapes['native']['comparisons'])
    for mode in ('norm','tokenwise'):
        rows=shapes[mode]['comparisons']
        assert len(rows)==30 and len({(r['sample_id'],r['depth']) for r in rows})==30
        assert all(r['ar_spec_exact'] for r in rows), (mode,[r for r in rows if not r['ar_spec_exact']])
    recurrence=get('wfd_recurrence/summary.json')
    assert recurrence['actual_graph_outputs_reproduced']
    diff=next(r for r in recurrence['comparisons']['batch'] if not r['exact'])
    assert diff['operator']=='transformer.core_block.0.mlp.fc/output'
    assert diff['differing_elements']==10511 and diff['max_abs_diff']==0.03125
    assert all(r['exact'] for r in recurrence['comparisons']['rowlinear'])
    fullaccum=next(r for r in recurrence['comparisons']['fullaccum_batch'] if not r['exact'])
    assert fullaccum['operator']==diff['operator'] and fullaccum['differing_elements']==25
    residual=get('wfd_recurrence_rowlinear/summary.json')
    assert residual['actual_graph_outputs_reproduced']
    diff2=next(r for r in residual['comparisons']['batch'] if not r['exact'])
    assert diff2['operator']=='transformer.core_block.1.norm_1/output'
    norm=get('wfd_norm/summary.json')
    assert norm['actual_outputs_reproduced'] and norm['no_attention_or_kv_in_this_control']
    assert norm['bf16_differing_elements']==72
    others={}
    for method in ('loopspec','copyloop','loopcache'):
        others[method]={mode:compact(get(f'{method}/{mode}/summary.json')) for mode in ('native','linear')}
        for mode in ('native','linear'):
            result=others[method][mode]
            assert result['ar_reproduced'] and len(result['comparisons'])==2
            if mode=='native':assert all(r['original_spec_reproduced'] for r in result['comparisons'])
        if method=='loopcache':
            assert all(r['all_final_decisions_equal_own_argmax'] for r in others[method]['native']['comparisons'])
        else:
            for case in others[method]['native']['comparisons']:
                assert len(case['draft_at_divergence'])==1
                assert case['draft_at_divergence'][0]['index']==case['first_divergence_token']-1
    code=[ROOT/'bench/huginn_operator_audit.py',*ROOT.glob('scripts/*huginn*operators.py'),
          ROOT/'scripts/diagnose_huginn_wfd_shapes.py',ROOT/'scripts/trace_huginn_wfd_stages.py',
          ROOT/'scripts/isolate_huginn_recurrence.py',ROOT/'scripts/isolate_huginn_norm.py',Path(__file__)]
    for path in code:sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    result=dict(wfd_shape_controls=shapes,wfd_first_operator=recurrence,wfd_residual_operator=residual,
        rmsnorm_identical_input_control=norm,other_framework_decisions=others,
        audit=dict(all_checks_passed=True,source_sha256=sources,
            wfd_native_ar_comparisons=30,wfd_rowwise_linear_norm_attention_exact=30,wfd_tokenwise_r_c_exact=30,
            precision='BF16 weights, states, hidden tensors and outputs retained; CUDA graph R enabled',
            limitation='Only WFD has completed the full 15-prompt arithmetic-shape isolation. The other three frameworks have native logits and limited linear-shape controls; their remaining differences are not fully attributed.'),
        diagnostic_only=True)
    write_json(DEST,result)
    return result


def report_section(result):
    norm=result['rmsnorm_identical_input_control']
    lines=['## 算子定位与同精度隔离（2026-11-27）','',
        '进一步使用同框架相同前缀逐层跟踪，保留 BF16 权重、初始化、hidden state 与 CUDA Graph R，不再用 FP32 eager 作为唯一隔离手段。',
        '',
        '**WFD 已定位到两个独立的数值来源。** math500:4 首个生成位置的前 8 次循环逐元素一致；第 9 次循环、首个 core block 的 MLP `fc` 最早产生差异。'
        '独立重放使用完全相同的起始 hidden、注入状态与前缀 KV，并精确复现原 AR 和 draft 的该次循环输出。'
        '该 `fc` 之前的 adapter、norm、QKV、RoPE Q、完整有效前缀 K/V、attention 输出和输出投影全部逐元素一致；'
        '同一行输入按 batch=2 或 batch=1 计算，35,840 个 fc 输出中 10,511 个不同，最大绝对差 0.03125。',
        '',
        '关闭 `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` 后，同一 fc 的不同元素减少到 25 个、最大差 0.00390625；'
        '仍未逐元素一致。固定为逐行线性层计算后，这次循环的所有已记录中间结果与单行 AR 完全一致。'
        '因此低精度中间累加与 GEMM 形状是已验证原因，单独关闭该开关不能保证完整序列一致。',
        '',
        '统一线性层后，残余差异最早出现在第 4 个生成位置、第 27 次循环、第二个 core block 的 RMSNorm。'
        '将同一个输入向量复制成 4 行、只运行该 RMSNorm（不含 attention、缓存或调度），即可精确复现：'
        f"单行 mean-square={norm['single_mean_square']:.16g}，四行时为 {norm['batch_mean_square']:.16g}，"
        'FP32 reduction 差 1.1920928955078125e-07；转回 BF16 并乘权重后，5,280 个输出中有 72 个不同，最大差 0.03125。'
        '这是归约顺序与 BF16 舍入边界共同导致的形状敏感性。',
        '',
        '| WFD 隔离设置 | 与自身 AR 完整 128-token 一致 |',
        '| --- | ---: |',
        '| 原始执行，depth=8 / depth=16 | 8/15 / 10/15 |',
        '| 线性层与 RMSNorm 固定逐行形状，coda attention 按单位置计算；两个深度合计 | 30/30 |',
        '| 整个 R/C 按单 token 算术形状计算，保留原投机调度、接受/拒绝、回滚与缓存管理；两个深度合计 | 30/30 |',
        '',
        '两个控制都保持 BF16 和 CUDA Graph R，保留原输入、32 循环及位置状态库。第二个控制包含未命中与回滚，'
        '说明这 15 题上的 WFD 完整序列分歧可通过统一数值执行形状消除，所检查案例无需修改采样或缓存逻辑。'
        '这些是诊断控制，会改变计算开销；未替换主表性能结果，也不代表所有输入上的形式化无错证明。',
        '',
        '**其余框架补充了真实首次分歧 logits。** 下表均为 gsm8k:0，首次分歧之前各自 AR/draft 已提交前缀相同；'
        'AR 与原 draft 的完整输出均通过跟踪复现。LoopCache 的每次最终提交均额外检查等于该 logits 的 argmax。',
        '',
        '| 方法 | depth | 首次分歧 token | 候选 ID（顺序固定） | AR logits | draft logits |',
        '| --- | ---: | ---: | --- | --- | --- |']
    for method, modes in result['other_framework_decisions'].items():
        for case in modes['native']['comparisons']:
            a=case['ar_at_divergence'];b=case['draft_at_divergence']
            if method=='loopcache':
                ids=sorted(a['tracked_logits'],key=int)
                av=a['tracked_logits'];bv=b['tracked_logits']
            else:
                b=b[0];ids=sorted({a['argmax'],b['argmax']})
                av={r['token']:r['logit'] for r in a['top_ten']};bv={r['token']:r['logit'] for r in b['top_ten']}
            lines.append(f"| {method} | {case['depth']} | {case['first_divergence_token']} | {' / '.join(map(str,ids))} | {' / '.join(str(av[i]) for i in ids)} | {' / '.join(str(bv[i]) for i in ids)} |")
    lines+=['',
        'LoopCache 在仅统一线性层的 gsm8k:0/depth=8 控制中恢复完整一致，depth=16 仍在第 37 token 分歧；'
        'LoopSpec/CopyLoop 的逐行 GEMM 控制仍存在分歧。因此，对这三种方法目前能够确认真实 logits 的近似并列翻转及部分形状敏感性，'
        '尚不能宣称所有差异都已定位到与 WFD 相同的算子，也不能完全排除其余缓存/调度问题。',
        '',
        '若要严格与当前 BF16 AR 逐 token 相同，需要让验证路径与 AR 的关键算子采用一致的归约及舍入语义。'
        '单改 seed、并列选择规则、最后 logits 的 dtype，或只关闭 BF16 低精度累加，都不足以保证这一点。',
        '',
        '[算子隔离结果与来源哈希](benchmarks/huginn_native_ar_20261127/operator_diagnosis.json)。'
        '完整原始中间张量保存在本机 results/huginn_operator_diagnosis_20261127；所有干预仅在诊断脚本或独立复制的服务包中启用。','']
    return '\n'.join(lines)


if __name__=='__main__':
    result=collect()
    print(json.dumps(result['audit'],indent=2))
