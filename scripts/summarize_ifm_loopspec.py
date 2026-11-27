"""Audit and report measured IFM LoopSpec acceptance, preserving old reports."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',default='full');args=p.parse_args()
    base=ROOT/'results/ifm_moe_loopspec_20261127'/args.tag
    destination=ROOT/'docs/benchmarks/ifm_moe_loopspec_20261127'/args.tag
    groups=defaultdict(list);baselines=[];hashes={};protocol=None;traces=[]
    for dataset in ('gsm8k','math500','humaneval'):
        dirs=sorted((base/dataset).glob(dataset+'_*'))
        assert len(dirs)==5,(dataset,len(dirs))
        for directory in dirs:
            ar=read_json(directory/'ar.json');baselines.append(ar)
            traces.append(dict(sample_id=ar['sample_id'],setting='ar',input_ids=ar['input_ids'],
                input_sha256=ar['input_sha256'],token_ids=ar['token_ids'],
                native_full_prefix_checks=ar['native_full_prefix_checks']))
            hashes[str((directory/'ar.json').relative_to(ROOT))]=hashlib.sha256((directory/'ar.json').read_bytes()).hexdigest()
            for setting in ('1','2','4','1:4'):
                path=directory/('d'+setting.replace(':','_')+'.json')
                r=read_json(path)
                if protocol is None:protocol=r['protocol']
                assert r['protocol']==ar['protocol']==protocol
                assert r['input_ids']==ar['input_ids']
                assert len(r['token_ids'])==protocol['max_new_tokens']==len(ar['token_ids'])
                assert r['ar_spec_exact']==(r['token_ids']==ar['token_ids'])
                counts=r['counts'];events=r['verification_events']
                assert len(events)==counts['final_verifications']==protocol['max_new_tokens']-1
                assert counts['x1_accepted']==sum(e['first']==e['prediction'] for e in events)
                assert counts['x1_rejected']==sum(e['first']!=e['prediction'] for e in events)
                assert counts['x2_accepted']==sum(e['first']!=e['prediction'] and e['second']==e['prediction'] for e in events)
                assert counts['x2_available_after_x1_fail']==sum(e['first']!=e['prediction'] and e['second'] is not None for e in events)
                assert counts['x2_accepted']+counts['x2_rejected']==counts['x2_available_after_x1_fail']
                assert [e['prediction'] for e in events]==r['token_ids'][1:]
                assert [e['index'] for e in events]==list(range(1,protocol['max_new_tokens']))
                hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
                groups[dataset,setting].append(r)
                traces.append(dict(sample_id=r['sample_id'],setting=setting,input_sha256=r['input_sha256'],
                    token_ids=r['token_ids'],ar_spec_exact=r['ar_spec_exact'],counts=counts,
                    first_eos_output_token=r['first_eos_output_token'],verification_events=events))
    # With identical committed prefixes and serial arithmetic, the dual run's
    # depth-1/depth-4 drafts must agree with the respective single-draft runs.
    for dataset in ('gsm8k','math500','humaneval'):
        for one,four,dual in zip(groups[dataset,'1'],groups[dataset,'4'],groups[dataset,'1:4']):
            assert one['sample_id']==four['sample_id']==dual['sample_id']
            if all(r['ar_spec_exact'] for r in (one,four,dual)):
                for a,b,c in zip(one['verification_events'],four['verification_events'],dual['verification_events']):
                    assert c['first']==a['first']
                    assert c['second']==(b['first'] if a['first']!=b['first'] else None)
    rows=[]
    for (dataset,setting),records in groups.items():
        count={key:sum(r['counts'][key] for r in records) for key in records[0]['counts']}
        row=dict(dataset=dataset,setting=setting,prompts=len(records),verifications=count['final_verifications'],
            x1_accepted=count['x1_accepted'],x1_rejected=count['x1_rejected'],
            x1_acceptance=count['x1_accepted']/count['final_verifications'],
            x2_accepted=count['x2_accepted'],x2_after_x1_fail=count['x2_accepted']/count['x1_rejected'] if count['x1_rejected'] else None,
            combined_acceptance=(count['x1_accepted']+count['x2_accepted'])/count['final_verifications'],
            pre_eos_verifications=sum(r['pre_eos_verifications'] for r in records),
            pre_eos_x1_accepted=sum(r['pre_eos_x1_accepted'] for r in records),
            pre_eos_x2_accepted=sum(r['pre_eos_x2_accepted'] for r in records),
            eos_requests=sum(r['first_eos_output_token'] is not None for r in records),
            ar_exact=sum(r['ar_spec_exact'] for r in records),counts=count)
        denom=row['pre_eos_verifications']
        row['pre_eos_x1_acceptance']=row['pre_eos_x1_accepted']/denom if denom else None
        row['pre_eos_combined_acceptance']=(row['pre_eos_x1_accepted']+row['pre_eos_x2_accepted'])/denom if denom else None
        rows.append(row)
    checks=[r for ar in baselines for r in ar['native_full_prefix_checks']]
    audit=dict(structural_checks_passed=True,requests=len(baselines)+sum(map(len,groups.values())),baseline_requests=len(baselines),
        speculative_requests=sum(map(len,groups.values())),ar_exact=sum(r['ar_exact'] for r in rows),
        native_prefix_matches=sum(r['same_argmax'] for r in checks),native_prefix_checked=len(checks),source_sha256=hashes)
    audit['self_ar_all_exact']=audit['ar_exact']==audit['speculative_requests']
    control_root=ROOT/'results/ifm_moe_loopspec_20261127'
    control_names=('fp32_native_control.json','fp32_no_tf32_native_control.json','fp32_no_tf32_full_prompt_control.json')
    controls={name:read_json(control_root/name) for name in control_names if (control_root/name).exists()}
    precise_name=('fp32_no_tf32_full_prompt_control.json' if 'fp32_no_tf32_full_prompt_control.json' in controls
        else 'fp32_no_tf32_native_control.json')
    precise=controls[precise_name]
    audit['fp32_no_tf32_control']=precise_name
    audit['fp32_no_tf32_argmax_matches']=precise['argmax_matches']
    audit['fp32_no_tf32_positions']=precise['positions']
    audit['fp32_no_tf32_max_logit_diff']=max(c['max_abs_logit_diff'] for r in precise['rows'] for c in r['comparisons'])
    write_json(destination/'summary.json',dict(protocol=protocol,rows=rows,audit=audit))
    write_json(destination/'precision_controls.json',controls)
    with (destination/'requests.jsonl').open('w') as stream:
        for trace in traces:stream.write(json.dumps(trace,separators=(',',':'),ensure_ascii=False)+'\n')
    with (destination/'acceptance.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=[key for key in rows[0] if key!='counts'],lineterminator='\n')
        writer.writeheader();writer.writerows({k:v for k,v in r.items() if k!='counts'} for r in rows)
    lines=['# IFM MoE Huginn：LoopSpec 接收率','',
        '模型：`IFM/LoopedLM-P1-moe-huginn-500b`，500B 是训练 token 数；8.783B resident / 1.566B activated 参数。'
        '25 专家、top-2、8 次循环，8 层 prelude / 12 层 core / 8 层 coda。','',
        '使用官方已训练 BF16 权重与原生类，manifest 全文件哈希验证、严格 state-dict 加载。'
        '保留原生 sigmoid router、专家及权重、对角注入、位置哈希初始化、RoPE 与编译的官方 RMSNorm CUDA 算子。'
        'A800 上用 PyTorch SDPA 替代发布环境的 FA3，专家计算选用官方 sequential GEMM 后端。','',
        '使用未修改的 LoopSpec `continue_pipelined` 调度器，适配 IFM pre/core/post 计算及分支独立的逻辑 KV。'
        '每个循环深度、post 读出深度均有独立缓存；命中复用在途分支，失败丢弃错误后代。'
        '为保持自身 AR/验证运算形状一致，lane 逐个执行；这是接收率诊断适配，不是完整 SGLang 服务适配，不报告加速比。','',
        f"GSM8K / MATH-500 / HumanEval 各前 5 题，batch=1，greedy，每题固定 {protocol['max_new_tokens']} 输出 token，忽略 EOS。"
        '输入是此前固定面板中的同一提示文本，使用本模型 tokenizer 重新编码并保存 token ID/hash。','',
        '**口径：** 接收率为最终完成验证的位置中，x1 草稿与完整 target argmax 相同的比例。'
        '首个 prefill token 不计；被丢弃分支上的未验证草稿不计分母。双草稿在第1次循环后采样 x1、第4次循环后采样 x2，第8次循环后完整验证；'
        'x2 条件接收率分母为所有 x1 失败，联合接收率为 x1 或 x2 命中数 / 最终验证数。','',
        '| 数据集 | 草稿采样时机 | x1 命中 / 最终验证 | x1 接收率 | 首 EOS 前 x1 接收率 | x2 命中 / x1 失败 | 联合接收率 | 与自身 AR 完整一致 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        x2=f"{r['x2_accepted']}/{r['x1_rejected']}" if ':' in r['setting'] else '—'
        eos_rate=f"{r['pre_eos_x1_acceptance']:.2%}" if r['pre_eos_x1_acceptance'] is not None else '—'
        timing='、'.join(f'第{d}次循环后采样' for d in r['setting'].split(':'))
        lines.append(f"| {r['dataset']} | {timing} | {r['x1_accepted']}/{r['verifications']} | {r['x1_acceptance']:.2%} | {eos_rate} | {x2} | {r['combined_acceptance']:.2%} | {r['ar_exact']}/{r['prompts']} |")
    lines+=['','仅统计到首个 EOS（包含 EOS 决策，最长 128 token）的对照：','',
        '| 数据集 | 每配置验证位置数 | 第1次循环后采样 | 第2次循环后采样 | 第4次循环后采样 | 第1次和第4次循环后采样，联合接收率 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for dataset in ('gsm8k','math500','humaneval'):
        selected={r['setting']:r for r in rows if r['dataset']==dataset}
        assert len({r['pre_eos_verifications'] for r in selected.values()})==1
        lines.append(f"| {dataset} | {selected['1']['pre_eos_verifications']} | {selected['1']['pre_eos_x1_acceptance']:.2%} | {selected['2']['pre_eos_x1_acceptance']:.2%} | {selected['4']['pre_eos_x1_acceptance']:.2%} | {selected['1:4']['pre_eos_combined_acceptance']:.2%} |")
    lines+=['',f"总计 {audit['speculative_requests']} 条投机请求，{audit['ar_exact']} 条与同适配器全深度无 draft AR 完整一致。"
        f"另外用官方整个前缀 forward 检查 {audit['native_prefix_checked']} 个位置，argmax 一致 {audit['native_prefix_matches']} 个；"
        '该项与同框架 AR 比较分别保留，不将数值差异隐藏为投机错误或忽略。','',
        f"关闭 TF32、使用 BF16 权重上转 FP32 的独立控制：每个数据集首题的{'完整提示' if precise.get('full_prompts') else '32 token 前缀'}各检查 4 个输出位置，"
        f"argmax 一致 {audit['fp32_no_tf32_argmax_matches']}/{audit['fp32_no_tf32_positions']}，"
        f"最大 logit 绝对差 {audit['fp32_no_tf32_max_logit_diff']:.6g}。"
        '这支持缓存路径与整段重算的数学语义一致；仅覆盖这些检查位置，不代表 BF16 全序列等价。'
        '官方 loader 默认开启 TF32；已运行的各组精度对照单独保存在 precision_controls.json。','',
        '固定长度协议会继续生成 EOS 之后的 token。为避免 EOS 后的重复输出抬高接收率，汇总 JSON/CSV 额外提供首个 EOS、'
        '遇到 EOS 的请求数，以及仅统计到首个 EOS（包含 EOS 决策）的 x1 接收计数；分母为零时记为 null。','',
        '接收率不等于任务正确率；此处不执行 HumanEval 代码，也不报告 pass@1 或数学准确率。样本较小，不能据此外推所有 MoE 或所有输入。','',
        '复现：[模型适配与环境说明](ifm_model_adapter.md)。先按 `scripts/prepare_ifm.py` 固定版本下载模型，再 source `scripts/ifm_env.sh`，'
        '使用 `.venvs/loopspec/bin/python scripts/test_ifm_loopspec.py --dataset <dataset>`，最后运行 `scripts/summarize_ifm_loopspec.py`。','',
        f"模型 revision：`{protocol['revision']}`；IFM commit：`{protocol['ifm_commit']}`；LoopSpec commit：`{protocol['loopspec_commit']}`。",
        '',f'[计数、协议与来源哈希](benchmarks/ifm_moe_loopspec_20261127/{args.tag}/summary.json)、'
        f'[CSV](benchmarks/ifm_moe_loopspec_20261127/{args.tag}/acceptance.csv)、'
        f'[逐请求 token 与验证事件](benchmarks/ifm_moe_loopspec_20261127/{args.tag}/requests.jsonl)、'
        f'[精度控制](benchmarks/ifm_moe_loopspec_20261127/{args.tag}/precision_controls.json)。','']
    (ROOT/'docs/ifm_moe_loopspec_acceptance.md').write_text('\n'.join(lines))
    from bench.a800_report import REPORT,markers,update_section
    begin,end=markers('ifm_moe_acceptance')
    text=REPORT.read_text()
    if begin not in text:
        offset=text.index('<details>')
        REPORT.write_text(text[:offset]+begin+'\n\n'+end+'\n\n'+text[offset:])
    overview=['# IFM MoE Huginn / LoopSpec 接收率','',
        '使用 IFM 官方 8.78B MoE Huginn（25 专家、top-2、8 循环）与未修改的 LoopSpec 调度器，适配原生层计算及逻辑 KV。'
        '以下为接收率诊断，lane 逐个执行，不作为主表 SGLang/CUDA Graph 加速结果。每数据集 5 题，每题 128 token。','',
        '| 数据集 | 第1次循环后采样 | 第2次循环后采样 | 第4次循环后采样 | 第1次和第4次循环后采样，联合接收率 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for dataset in ('gsm8k','math500','humaneval'):
        selected={r['setting']:r for r in rows if r['dataset']==dataset}
        overview.append(f"| {dataset} | {selected['1']['x1_acceptance']:.2%} | {selected['2']['x1_acceptance']:.2%} | {selected['4']['x1_acceptance']:.2%} | {selected['1:4']['combined_acceptance']:.2%} |")
    overview+=['',f"{audit['ar_exact']}/{audit['speculative_requests']} 条投机序列与自身完整深度 AR 完全一致。"
        '分母为实际完成最终验证的位置，排除 prefill 首 token 与未验证的废弃分支。',
        f"官方 BF16 整段重算的前缀 argmax 核对为 {audit['native_prefix_matches']}/{audit['native_prefix_checked']}；"
        f"关闭 TF32 的 FP32 控制为 {audit['fp32_no_tf32_argmax_matches']}/{audit['fp32_no_tf32_positions']}。",
        '', '[协议、逐项计数与适配限制](ifm_moe_loopspec_acceptance.md)。']
    update_section('ifm_moe_acceptance','\n'.join(overview))
    print(json.dumps(dict(rows=rows,audit={k:v for k,v in audit.items() if k!='source_sha256'}),indent=2))


if __name__=='__main__':main()
