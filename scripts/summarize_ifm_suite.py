"""Validate per-token events and summarize four matched-depth loop-MoE runs."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import digest,read_json,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',help='Audit only these comma-separated model keys')
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    suite=read_json(ROOT/'configs/speculation_ifm_suite.json')
    if args.models:
        assert args.audit_only,'Subset audits do not replace the complete report'
        keys=args.models.split(',');suite['models']=[m for m in suite['models'] if m['key'] in keys]
        assert len(suite['models'])==len(keys)
    base=ROOT/'results/ifm_moe_suite_20261127'
    destination=ROOT/'docs/benchmarks/ifm_moe_suite_20261127'
    groups=defaultdict(list);protocols={};baselines=defaultdict(list);hashes={};traces=[];inputs={};precision={};legacy_checks=0
    for model in suite['models']:
        key=model['key'];quarter,half=model['loops']//4,model['loops']//2
        settings=(str(quarter),str(half),f'{quarter}:{half}')
        for dataset in suite['datasets']:
            directories=sorted((base/key/'full'/dataset).glob(dataset+'_*'))
            assert len(directories)==suite['samples_per_dataset'],(key,dataset,len(directories))
            for directory in directories:
                ar_path=directory/'ar.json';ar=read_json(ar_path);baselines[key].append(ar)
                hashes[str(ar_path.relative_to(ROOT))]=hashlib.sha256(ar_path.read_bytes()).hexdigest()
                assert ar['protocol']['model']==model['repo'] and ar['protocol']['revision']==model['revision']
                assert ar['protocol']['resident_parameters']==model['parameters']
                assert ar['input_sha256']==digest(ar['input_ids'])
                assert ar['native_full_prefix_checks'][0]['max_abs_logit_diff']==0
                if key=='huginn':
                    old=ROOT/'results/ifm_moe_loopspec_20261127/full'/dataset/directory.name/'ar.json'
                    if old.exists():
                        reference=read_json(old)
                        assert reference['input_ids']==ar['input_ids'] and reference['token_ids']==ar['token_ids']
                        legacy_checks+=1
                prior=inputs.setdefault(ar['sample_id'],ar['input_ids'])
                assert prior==ar['input_ids'],'Models did not receive identical input token IDs'
                if key not in protocols:protocols[key]=ar['protocol']
                assert ar['protocol']==protocols[key]
                traces.append(dict(model=key,setting='ar',sample_id=ar['sample_id'],input_ids=ar['input_ids'],
                    token_ids=ar['token_ids'],native_full_prefix_checks=ar['native_full_prefix_checks']))
                matched={}
                for setting in settings:
                    path=directory/('d'+setting.replace(':','_')+'.json');r=read_json(path)
                    assert r['protocol']==ar['protocol'] and r['input_ids']==ar['input_ids']
                    assert len(r['token_ids'])==suite['output_tokens']==len(ar['token_ids'])
                    assert r['ar_spec_exact']==(r['token_ids']==ar['token_ids'])
                    events=r['verification_events'];c=r['counts'];n=suite['output_tokens']-1
                    assert len(events)==c['final_verifications']==n
                    assert [e['index'] for e in events]==list(range(1,n+1))
                    assert [e['prediction'] for e in events]==r['token_ids'][1:]
                    assert c['x1_accepted']==sum(e['first']==e['prediction'] for e in events)
                    assert c['x1_rejected']==n-c['x1_accepted']
                    assert c['x2_accepted']==sum(e['first']!=e['prediction'] and e['second']==e['prediction'] for e in events)
                    assert c['x2_available_after_x1_fail']==sum(e['first']!=e['prediction'] and e['second'] is not None for e in events)
                    assert c['x2_rejected']+c['x2_accepted']==c['x2_available_after_x1_fail']
                    assert c['started_branches']==c['discarded_branches'],'Unreleased or multiply counted branch'
                    eos=r['first_eos_output_token']
                    before=[e for e in events if eos is None or e['index']<eos]
                    assert r['pre_eos_verifications']==len(before)
                    assert r['pre_eos_x1_accepted']==sum(e['first']==e['prediction'] for e in before)
                    assert r['pre_eos_x2_accepted']==sum(e['first']!=e['prediction'] and e['second']==e['prediction'] for e in before)
                    groups[key,dataset,setting].append(r);matched[setting]=r
                    hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
                    traces.append(dict(model=key,setting=setting,sample_id=r['sample_id'],token_ids=r['token_ids'],
                        ar_spec_exact=r['ar_spec_exact'],first_eos_output_token=eos,counts=c,verification_events=events))
                if all(r['ar_spec_exact'] for r in matched.values()):
                    for a,b,c in zip(*(matched[s]['verification_events'] for s in settings)):
                        assert a['prediction']==b['prediction']==c['prediction']
                        assert a['first']==c['first']
                        assert c['second']==(b['first'] if a['first']!=b['first'] else None)
        precision[key]=read_json(base/key/'fp32_no_tf32_full_prompt_control.json')
        assert precision[key]['tf32'] is False and precision[key]['full_prompts'] is True
    source_hashes={json.dumps(p['adapter_sha256'],sort_keys=True) for p in protocols.values()}
    assert len(source_hashes)==1
    rows=[]
    for (key,dataset,setting),records in groups.items():
        counts={k:sum(r['counts'][k] for r in records) for k in records[0]['counts']}
        den=counts['final_verifications'];pre=sum(r['pre_eos_verifications'] for r in records)
        one=counts['x1_accepted'];two=counts['x2_accepted']
        row=dict(model=key,dataset=dataset,setting=setting,requests=len(records),verifications=den,
            x1_accepted=one,x2_accepted=two,x1_acceptance=one/den,combined_acceptance=(one+two)/den,
            x2_rescue_given_x1_failure=two/counts['x1_rejected'] if counts['x1_rejected'] else None,
            pre_eos_verifications=pre,
            pre_eos_x1_accepted=sum(r['pre_eos_x1_accepted'] for r in records),
            pre_eos_x2_accepted=sum(r['pre_eos_x2_accepted'] for r in records),
            ar_exact=sum(r['ar_spec_exact'] for r in records),eos_requests=sum(r['first_eos_output_token'] is not None for r in records))
        row['pre_eos_combined_acceptance']=(row['pre_eos_x1_accepted']+row['pre_eos_x2_accepted'])/pre if pre else None
        rows.append(row)
    totals=[]
    for model in suite['models']:
        key=model['key'];quarter,half=model['loops']//4,model['loops']//2
        singles=[r for r in rows if r['model']==key and r['setting']==str(quarter)]
        halves=[r for r in rows if r['model']==key and r['setting']==str(half)]
        dual=[r for r in rows if r['model']==key and ':' in r['setting']]
        den=sum(r['verifications'] for r in dual);before=sum(r['pre_eos_verifications'] for r in dual)
        checks=[c for ar in baselines[key] for c in ar['native_full_prefix_checks']]
        control=precision[key]
        totals.append(dict(model=key,loops=model['loops'],q1=quarter,q2=half,
            x1_acceptance=sum(r['x1_accepted'] for r in singles)/den,
            half_acceptance=sum(r['x1_accepted'] for r in halves)/den,
            combined_acceptance=sum(r['x1_accepted']+r['x2_accepted'] for r in dual)/den,
            pre_eos_combined_acceptance=sum(r['pre_eos_x1_accepted']+r['pre_eos_x2_accepted'] for r in dual)/before if before else None,
            combined_hits=sum(r['x1_accepted']+r['x2_accepted'] for r in dual),verifications=den,
            ar_exact=sum(r['ar_exact'] for r in rows if r['model']==key),
            speculative_requests=sum(r['requests'] for r in rows if r['model']==key),
            native_prefix_matches=sum(c['same_argmax'] for c in checks),native_prefix_positions=len(checks),
            fp32_matches=control['argmax_matches'],fp32_positions=control['positions'],
            fp32_max_logit_diff=max(c['max_abs_logit_diff'] for r in control['rows'] for c in r['comparisons'])))
    audit=dict(structural_checks_passed=True,baseline_requests=sum(map(len,baselines.values())),
        speculative_requests=sum(r['requests'] for r in rows),ar_exact=sum(r['ar_exact'] for r in rows),
        source_sha256=hashes,identical_prompt_token_ids_across_models=True if len(suite['models'])>1 else None,
        matched_single_dual_readouts=True,
        huginn_legacy_ar_sequence_matches=legacy_checks)
    audit['self_ar_all_exact']=audit['ar_exact']==audit['speculative_requests']
    if args.audit_only:
        print(json.dumps(dict(totals=totals,audit={k:v for k,v in audit.items() if k!='source_sha256'}),indent=2))
        return
    write_json(destination/'summary.json',dict(suite=suite,protocols=protocols,rows=rows,totals=totals,audit=audit))
    write_json(destination/'precision_controls.json',precision)
    snapshots={}
    for name,expected in next(iter(protocols.values()))['adapter_sha256'].items():
        content=(ROOT/name).read_bytes();assert hashlib.sha256(content).hexdigest()==expected
        snapshots[name]=dict(sha256=expected,source=content.decode())
    write_json(destination/'adapter_sources.json',snapshots)
    with (destination/'requests.jsonl').open('w') as stream:
        for r in traces:stream.write(json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n')
    with (destination/'acceptance.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    lines=['# 四种 IFM loop MoE：LoopSpec 接收率','',
        '新增 Ouro、Middle、Middle + input injection 三种已训练模型；同轮重测 Huginn。'
        '均为 IFM Part I 的 500B 训练 token 端点，约 8.78B 常驻、1.56B 激活参数，25 专家、top-2。'
        '这些是同一模型系列的不同结构，不代表多个独立模型家族。','',
        '所有模型使用相同的 GSM8K、MATH-500、HumanEval 前 5 题与完全相同的输入 token ID；greedy、'
        'batch=1、BF16、每题固定 128 输出 token，首个 prefill token 不计入接收率。'
        '无 draft 的同适配器全深度 AR 作为输出一致性基准；另做官方完整前缀 BF16 与关闭 TF32 的 FP32 对照。','',
        '草稿采样时机与完整验证时机逐模型列在下表。循环次数不等于包含 prelude/coda 后的总计算量。'
        'Huginn 旧实验在第1次循环后采样 x1、第4次循环后采样 x2，第8次循环后完整验证，联合接收率 39.74%；'
        '本表改为第2次循环后采样 x1、第4次循环后采样 x2，第8次循环后完整验证，以本轮结果作直接对照。','',
        '| 模型 | 循环结构 | 初态 / 注入 | 草稿采样与完整验证时机 |',
        '| --- | --- | --- | --- |']
    names={'ouro':'MoE Ouro','middle':'MoE Middle','middle_injection':'MoE Middle + input injection','huginn':'MoE Huginn'}
    for model in suite['models']:
        key=model['key'];p=protocols[key]
        topology=f"{p['prelude_layers']} prelude + {p['core_layers']} core × {p['loop_times']} + {p['coda_layers']} coda"
        lines.append(f"| [{names[key]}](https://huggingface.co/{model['repo']}) | {topology} | {p['initial_state']} / {p['injection']} | x1 第{p['loop_times']//4}次、x2 第{p['loop_times']//2}次循环后采样；第{p['loop_times']}次循环后完整验证 |")
    lines+=['','## 三数据集合计','',
        '| 模型 | x1 采样时机与接收率 | 较深单草稿采样时机与接收率 | 双草稿联合接收率 | 联合命中 / 验证 | 截至首 EOS 联合接收率 | 与自身 AR 完整一致 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in totals:
        lines.append(f"| {names[r['model']]} | 第{r['q1']}次循环后采样：{r['x1_acceptance']:.2%} | 第{r['q2']}次循环后采样：{r['half_acceptance']:.2%} | {r['combined_acceptance']:.2%} | {r['combined_hits']}/{r['verifications']} | {r['pre_eos_combined_acceptance']:.2%} | {r['ar_exact']}/{r['speculative_requests']} |")
    lines+=['','## 按数据集的双草稿联合接收率','',
        '| 模型 | GSM8K | MATH-500 | HumanEval |','| --- | ---: | ---: | ---: |']
    for model in suite['models']:
        key=model['key'];dual={r['dataset']:r for r in rows if r['model']==key and ':' in r['setting']}
        values=' | '.join(f"{dual[d]['combined_acceptance']:.2%}" for d in suite['datasets'])
        lines.append(f"| {names[key]} | {values} |")
    lines+=['','## 官方前缀与精度核对','',
        '| 模型 | BF16 官方前缀 argmax 一致 | FP32、关闭 TF32 argmax 一致 | FP32 最大 logit 绝对差 |',
        '| --- | ---: | ---: | ---: |']
    for r in totals:
        lines.append(f"| {names[r['model']]} | {r['native_prefix_matches']}/{r['native_prefix_positions']} | {r['fp32_matches']}/{r['fp32_positions']} | {r['fp32_max_logit_diff']:.6g} |")
    lines+=['',f"共 {audit['baseline_requests']} 条无 draft AR、{audit['speculative_requests']} 条投机请求，"
        f"其中 {audit['ar_exact']} 条投机输出与各自 AR 完全一致。每个设置、每个数据集共 635 次最终验证；"
        '排除 prefill 首 token 和被丢弃分支上未完成验证的草稿。联合命中指 x1 或 x2 与完整 target argmax 相同。','',
        '原生类、权重、router、专家、初态与注入均保留；RMSNorm 使用官方 CUDA 源码。'
        'A800 使用相同 PyTorch SDPA 和官方 sequential expert GEMM 后端；LoopSpec 调度器未修改，lane 逐个执行。'
        '这是接收率测试，不报告服务吞吐量或加速比。','',
        'BF16 的完整前缀重算与缓存路径可能因运算形状出现数值差异，表中单独保留。'
        'FP32 使用原始 BF16 权重上转，分别对每个数据集首题的完整提示检查前 4 个输出位置；'
        '该控制不等于 BF16 全序列等价。固定长度结果含 EOS 后输出；CSV 另给出截至首个 EOS（含 EOS 决策）的统计。'
        '本轮不评估数学准确率或 HumanEval pass@1，也不据此把模型间差异单独归因于 MoE。','',
        '## 复现与数据','',
        '先按[原生适配说明](ifm_model_adapter.md)准备环境、固定 IFM 源码和 Huginn 权重。'
        '然后 source `scripts/ifm_env.sh`，运行 `scripts/prepare_ifm_suite.py --download`，'
        '再运行 `scripts/run_ifm_suite.py --gpus 0,1,2,3,4,5,6,7`。模型 revision、manifest、'
        'IFM/LoopSpec commit、环境版本及测量源码哈希均记录在汇总文件中。'
        '准备与启动阶段需要联网/GPU 权限，所有写入限定在项目内。','',
        '[汇总与来源哈希](benchmarks/ifm_moe_suite_20261127/summary.json)、'
        '[CSV](benchmarks/ifm_moe_suite_20261127/acceptance.csv)、'
        '[逐请求 token 和验证事件](benchmarks/ifm_moe_suite_20261127/requests.jsonl)、'
        '[精度对照](benchmarks/ifm_moe_suite_20261127/precision_controls.json)、'
        '[测量源码快照](benchmarks/ifm_moe_suite_20261127/adapter_sources.json)。','']
    (ROOT/'docs/ifm_moe_suite_acceptance.md').write_text('\n'.join(lines))
    from bench.a800_report import REPORT,markers,update_section
    begin,end=markers('ifm_moe_suite');text=REPORT.read_text()
    if begin not in text:
        offset=text.index('<details>');REPORT.write_text(text[:offset]+begin+'\n\n'+end+'\n\n'+text[offset:])
    overview=['# 四种 IFM loop MoE / 相同相对深度接收率','',
        '在相同输入、相同算子后端上测试四种 IFM MoE 结构。每数据集 5 题、每题固定 128 token。'
        '草稿采样时机与完整验证时机逐模型列在下表；Huginn 在本轮重新测量第2次、第4次循环后采样，第8次循环后完整验证。','',
        '| 模型 | 草稿采样与完整验证时机 | GSM8K 联合 | MATH-500 联合 | HumanEval 联合 | 合计联合 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for r in totals:
        dual={v['dataset']:v for v in rows if v['model']==r['model'] and ':' in v['setting']}
        values=' | '.join(f"{dual[d]['combined_acceptance']:.2%}" for d in suite['datasets'])
        overview.append(f"| {names[r['model']]} | x1 第{r['q1']}次、x2 第{r['q2']}次循环后采样；第{r['loops']}次循环后完整验证 | {values} | {r['combined_acceptance']:.2%} |")
    overview+=['',f"{audit['ar_exact']}/{audit['speculative_requests']} 条投机序列与各模型自身无 draft AR 完全一致。"
        '本节只比较接收率，不报告加速比；模型来自同一 IFM 系列，不能据此单独归因 MoE。','',
        '[逐项计数、精度核对与适配限制](ifm_moe_suite_acceptance.md)。']
    update_section('ifm_moe_suite','\n'.join(overview))
    print(json.dumps(dict(totals=totals,audit={k:v for k,v in audit.items() if k!='source_sha256'}),indent=2))


if __name__=='__main__':main()
