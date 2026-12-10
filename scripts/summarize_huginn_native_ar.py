"""Keep native AR/speculation correctness separate from cross-stack HF checks."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json
from bench.a800_report import REPORT,markers,update_section

BASE=ROOT/'results/huginn_native_ar_20261126'
DEST=ROOT/'docs/benchmarks/huginn_native_ar_20261127'


def main():
    methods,checksums,comparisons={},{},[]
    references={r['sample_id']:r for r in map(json.loads,(ROOT/'results/huginn_humaneval_20261126/huginn_bank_v2/full/reference/reference_huginn-3.5b_d8_b1_greedy.jsonl').read_text().splitlines())}
    base=ROOT/'results/huginn_humaneval_20261126/huginn_bank_v2/full/main'
    for method in ('wfd','loopspec','copyloop','loopcache'):
        summary=read_json(BASE/method/'summary.json')
        raw=BASE/method/'ar_records.jsonl'
        rows=[json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
        assert len(rows)==15 and {r['sample_id'] for r in rows}==set(references)
        checksums[str(raw.relative_to(ROOT))]=hashlib.sha256(raw.read_bytes()).hexdigest()
        native={r['sample_id']:r for r in rows}
        for depth in (8,16):
            path=base/f'{method}_huginn-3.5b_d{depth}_b1_greedy.jsonl'
            observed=[json.loads(s) for s in path.read_text().splitlines()]
            checksums[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
            assert len(observed)==45
            for sid,ar in native.items():
                selected=[r for r in observed if r['sample_id']==sid]
                assert len(selected)==3 and all(r['token_ids']==selected[0]['token_ids'] for r in selected)
                assert ar['input_ids']==selected[0]['input_ids']==references[sid]['input_ids']
                assert ar['model_manifest_sha256']==selected[0]['model_manifest_sha256']==references[sid]['model_manifest_sha256']
                assert len(ar['token_ids'][0])==128
                expected=next(c for c in summary['comparisons'] if c['sample_id']==sid and c['draft_depth']==depth)
                assert expected['ar_spec_exact']==(ar['token_ids']==selected[0]['token_ids'])
                assert expected['ar_hf_exact']==(ar['token_ids']==references[sid]['token_ids'])
        methods[method]=summary
        comparisons.extend(dict(method=method,**row) for row in summary['comparisons'])
    wfd,precision=[],[]
    for sid in ('gsm8k_4','math500_4','humaneval_2'):
        pair=read_json(BASE/'wfd_logits'/sid/'summary.json')
        assert pair['native_ar_reproduced'] and pair['spec_full_sequences_reproduced'] and pair['all_decisions_equal_own_argmax']
        wfd.append(pair)
        control=read_json(BASE/'fp32_eager'/sid/'summary.json')
        assert all(row['ar_spec_exact'] for row in control['comparisons'])
        precision.append({k:v for k,v in control.items() if k!='baseline_tokens'})
        for row in precision[-1]['comparisons']:row.pop('token_ids')
    prefill={}
    for method in ('loopspec','copyloop'):
        source=ROOT/'results/huginn_divergence_20261126/prefill_v2'/method/'summary.json'
        record=read_json(source)
        assert record['all_first_tokens_equal_logit_argmax']
        for row in record['rows']:
            ar=next(r for r in map(json.loads,(BASE/method/'ar_records.jsonl').read_text().splitlines()) if r['sample_id']==row['sample_id'])
            assert ar['token_ids'][0][0]==row['actual_first_token']
        prefill[method]=record
    audit=dict(all_checks_passed=True,native_ar_requests=60,models=['huginn-3.5b'],datasets=['gsm8k','math500','humaneval'],
        samples_per_dataset=5,output_tokens=128,batch_size=1,target_recurrences=32,dtype='bfloat16',seed=20261125,
        native_ar_vs_spec_comparisons=120,reused_speculative_requests=360,all_three_spec_repeats_identical=True,
        source_request_sha256=checksums,wfd_same_engine_logit_pairs=6,wfd_fp32_eager_pairs_exact=6,
        note='Native AR diagnostics are the primary check for drafting correctness. HF is a separate cross-stack reference. LoopCache uses an explicit serial native-operator adapter because it has no public AR decoder.')
    result=dict(methods=methods,wfd_logits=wfd,fp32_control=precision,prefill_control=prefill,audit=audit)
    operator_path=DEST/'operator_diagnosis.json'
    if operator_path.exists():
        result['operators']=read_json(operator_path)
        assert result['operators']['audit']['all_checks_passed']
    DEST.mkdir(parents=True,exist_ok=True)
    write_json(DEST/'summary.json',result)
    write_json(DEST/'audit.json',audit)
    with (DEST/'native_comparisons.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]),lineterminator='\n');writer.writeheader();writer.writerows(comparisons)
    report=render_report(result)
    (ROOT/'docs/huginn_correctness_diagnosis.md').write_text(report)
    begin,end=markers('native_ar_diagnosis')
    text=REPORT.read_text()
    if begin not in text:
        offset=text.index('<details>')
        REPORT.write_text(text[:offset]+begin+'\n\n'+end+'\n\n'+text[offset:])
    lines=['# Huginn 同框架 AR / draft 正确性复核','',
        '先前 HF 检查是跨框架参考，不能单凭该差异判断投机逻辑。已补跑每种框架自己的完整深度 AR，每方法 15 题、128 token、相同 BF16 权重/输入/位置初始化。'
        'WFD、LoopSpec、CopyLoop 使用现有无 draft 入口；LoopCache 使用原生行运算与 indexed Triton 的单位置全深度适配，不称为原项目公开 AR 接口。','',
        '| 方法 | depth=8：与自身 AR 完整一致 | depth=16：与自身 AR 完整一致 | 自身 AR 与 HF 完整一致 |',
        '| --- | ---: | ---: | ---: |']
    for method,m in methods.items():lines.append(f"| {method} | {m['exact_by_draft_depth']['8']}/15 | {m['exact_by_draft_depth']['16']}/15 | {m['ar_hf_exact_samples']}/15 |")
    lines+=['','仍存在同框架完整序列差异；已定位的 WFD 首次分歧为并列/近似并列 logits 的排序变化，实际决策均等于自身 argmax。'
        '三个样本的六个 FP32 eager AR/draft 对照全部一致；该对照也改变了 attention 执行内核，不能单独隔离精度与 kernel 的贡献。'
        '尚未把 LoopSpec、CopyLoop、LoopCache 全部分歧逐一归因。历史 HF 标记保留，同框架检查与之分开呈现。','',
        '[完整诊断与 logits 证据](huginn_correctness_diagnosis.md)、[逐题 AR/draft 对比](benchmarks/huginn_native_ar_20261127/native_comparisons.csv)。']
    if 'operators' in result:
        lines[-3]='进一步定位到 WFD 的 MLP fc 低精度累加与 RMSNorm reduction 随批形状变化。保留 BF16、CUDA Graph R 及原投机调度，统一关键算子形状后，15 题 × 两个深度共 30/30 组恢复与自身 AR 完整一致。LoopSpec、CopyLoop、LoopCache 也捕获到真实 logits 的近似并列翻转，其余差异尚未全部定位。主表历史严格序列标记保留。'
    update_section('native_ar_diagnosis','\n'.join(lines))
    print(json.dumps({m:{'ar_spec_exact':v['exact_by_draft_depth'],'ar_hf_exact':v['ar_hf_exact_samples']} for m,v in methods.items()},indent=2))


def render_report(result):
    lines=['# Huginn 完整序列差异：同框架 AR / draft 诊断','',
        '日期：2026-11-26–27。主检查使用各框架自己的无 draft 全深度 AR，HF 仅保留为跨框架辅助参考。'
        '此前报告只用 HF 作为当前延迟矩阵的完整参考，因此“与 HF 不一致”不应直接解释成“投机接受/拒绝逻辑出错”。','',
        '## 对照协议与结果','',
        '同一 Huginn 固定权重、BF16、32 循环、相同输入 token ID、seed=20261125 与位置初始化库；'
        'GSM8K/MATH-500/HumanEval 各前 5 题、batch=1、128 输出 token。新增 60 条 AR 请求，与 360 条已有投机请求对照；'
        '每组投机三次重复输出完全相同，表中每题仅计一次。诊断耗时不用于 AR 加速比。','',
        'WFD 通过相同 CUDA Graph R 实现执行全深度串行 AR；LoopSpec/CopyLoop 不传 --loopspec，使用 LoopedRecurrentServingModel 完整前向。'
        'LoopCache 没有公开 batch AR 解码器，采用同一 BatchModel 的 prepare_batch、initialize_rows、advance_rows×32、finish_rows 与同一 indexed_batch_attention Triton kernel，'
        '宽度固定 1、无草稿、无提前提交。该项是明确记录的诊断适配。','',
        '| 方法 | 与自身 AR 完整一致：depth 8 | 与自身 AR 完整一致：depth 16 | 自身 AR 与 HF 完整一致 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for method,r in result['methods'].items():lines.append(f"| {method} | {r['exact_by_draft_depth']['8']}/15 | {r['exact_by_draft_depth']['16']}/15 | {r['ar_hf_exact_samples']}/15 |")
    lines+=['','跨框架差异和同框架 draft 差异都存在，不能相互替代。例如 gsm8k:0 的 LoopSpec/CopyLoop 首 token 为 428，'
        '自己的 AR 首 token 同为 428，而 HF 为 269。该首 token 差异不经过投机验证，不能归因于 draft。','',
        '## 采样与首次分歧 logits','',
        '所有请求 mode=greedy。服务端实际 temperature=0、top_k=-1、top_p=1；SGLang 在 greedy 分支执行 torch.argmax，'
        'LoopSpec/CopyLoop 的 GreedyDecisionPolicy 同样为 torch.argmax；LoopCache 为 logits.argmax；WFD 的 direct/draft/verify 均以 argmax 决策。'
        '配置文件中 temperature=0.7 仅供非 greedy 模式，不是本轮生效温度。','',
        '重跑三条 WFD 样本的两个草稿深度，AR 和投机完整输出分别复现原结果，且所有实际直接/验证决策均等于各自 logits 的 argmax。'
        '首次分歧之前 AR/draft 输入前缀相同，以下 logits 来自同一 WFD graph R 实现：','',
        '| 样本 | 深度 | 首次分歧 token | 候选 token ID | AR logits | draft logits |',
        '| --- | ---: | ---: | --- | --- | --- |']
    for sample in result['wfd_logits']:
        for case in sample['cases']:
            f=case['first_divergence']
            if f:
                ids=sorted(f['native_ar']['tracked_logits'],key=int)
                lines.append(f"| {sample['sample_id']} | {case['depth']} | {case['first_divergence_token']} | {' / '.join(ids)} | {' / '.join(str(f['native_ar']['tracked_logits'][i]) for i in ids)} | {' / '.join(str(f['spec']['tracked_logits'][i]) for i in ids)} |")
    lines+=['','math500:4 的第 9 个 token：AR 对 token 1742 与 56690 都给出 13.6875，argmax 选择较小索引 1742；'
        'draft 对 token 1742 给出 13.625，对 56690 给出 13.6875，因此选择 56690。两个分支都遵守相同 argmax 规则；'
        '差异发生在模型算出的 logits 上，不是随机抽样或不一致的并列处理。该量级为对应 BF16 区间的一档表示间隔。','',
        '## 精度辅助对照与归因边界','',
        '将相同 BF16 已舍入权重和初始状态上转 FP32，使用本框架 eager AR/draft：上述三题、两个草稿深度共 6/6 组的 128-token 完整序列一致。'
        '因 varlen Flash 不支持 FP32，FP32 控制关闭 CUDA Graph 并走参考 attention 路径；该实验同时改变精度和 kernel，'
        '只能支持数值执行路径对这些案例有影响，不能声称单独隔离了 BF16 或证明其他方法全部差异都同源。','',
        '已排除所检查案例中的随机采样选错；已观察到跨框架 prefill 差异和同框架并列/近似并列 logits 排序变化。'
        'WFD 的不同 wave 宽度、逐行 varlen attention 和多位置 coda 与串行 AR 的运算形状不同，在 BF16 中会形成数值差异。'
        'LoopSpec、CopyLoop、LoopCache 也保留同框架 AR/draft 不一致，尚未逐位置完成层级归因，不能据此排除其缓存/调度实现问题。','',
        '[逐题比较 CSV](benchmarks/huginn_native_ar_20261127/native_comparisons.csv)、[完整 logits 与对照汇总](benchmarks/huginn_native_ar_20261127/summary.json)、'
        '[来源哈希审计](benchmarks/huginn_native_ar_20261127/audit.json)。原始 AR 输出位于本机 results/huginn_native_ar_20261126；'
        '所有诊断与历史性能记录分目录保存，主表严格序列差异标记不清除。','']
    if 'operators' in result:
        from scripts.summarize_huginn_operator_diagnosis import report_section
        lines+=['',report_section(result['operators'])]
    return '\n'.join(lines)


if __name__=='__main__':main()
