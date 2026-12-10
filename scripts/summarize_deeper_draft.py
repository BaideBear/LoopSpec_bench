"""Audit real shallow/deep speculative branch runs and independent AR controls."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import digest,read_json,write_json


def main():
    config=read_json(ROOT/'configs/deeper_draft.json')
    base=ROOT/'results/deeper_draft_20261127/full'
    destination=ROOT/'docs/benchmarks/deeper_draft_20261127'
    # Independent complete native no-draft controls for all three dense models,
    # run after the acceptance workers have released their GPUs.
    controls={};processes=[]
    for gpu,model in enumerate(m for m in config['models'] if not m.startswith('ifm-')):
        path=base/model/'native_ar_control.json'
        if not path.exists():
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu)
            stream=(ROOT/f'local/deeper_draft/{model}.native_ar.log').open('w')
            process=subprocess.Popen([str(ROOT/'.venvs/wfd/bin/python'),str(ROOT/'scripts/validate_deeper_dense_ar.py'),
                '--model',model],env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            processes.append((process,stream,model))
    for process,stream,model in processes:
        code=process.wait();stream.close();assert code==0,(model,'native AR control failed')
    rows=[];protocols={};hashes={};traces=[];baseline_count=0;moe_legacy_checks=0
    for model in config['models']:
        protocol=read_json(base/model/'protocol.json');protocols[model]=protocol
        depth=protocol['total_depth'];q,h,t=depth//4,depth//2,3*depth//4
        settings=[str(q),str(h),str(t),f'{q}:{h}',f'{h}:{t}']
        records={setting:[] for setting in settings}
        if not model.startswith('ifm-'):
            control=read_json(base/model/'native_ar_control.json')
            assert control['exact']==control['requests']==15
            controls[model]=control
        for dataset in config['datasets']:
            directories=sorted((base/model/dataset).glob(dataset+'_*'))
            assert len(directories)==config['samples_per_dataset']
            grouped={setting:[] for setting in settings}
            for directory in directories:
                ar_path=directory/'ar.json';ar=read_json(ar_path)
                assert ar['protocol']==protocol and ar['target_regression_exact']
                assert digest(ar['input_ids'])==ar['input_sha256']
                assert len(ar['token_ids'])==config['output_tokens']
                hashes[str(ar_path.relative_to(ROOT))]=hashlib.sha256(ar_path.read_bytes()).hexdigest()
                if model in controls:
                    native=next(r for r in controls[model]['rows'] if r['sample_id']==ar['sample_id'])
                    assert native['adapter_ar_sha256']==hashes[str(ar_path.relative_to(ROOT))]
                    assert native['token_ids']==ar['token_ids']
                baseline_count+=1
                traces.append(dict(model=model,setting='ar',sample_id=ar['sample_id'],input_ids=ar['input_ids'],
                    token_ids=ar['token_ids'],control_checks=ar['control_checks']))
                sample_results={}
                for setting in settings:
                    path=directory/('d'+setting.replace(':','_')+'.json');r=read_json(path)
                    assert r['protocol']==protocol and r['input_ids']==ar['input_ids']
                    assert len(r['token_ids'])==config['output_tokens']
                    assert r['ar_spec_exact']==(r['token_ids']==ar['token_ids'])
                    c=r['counts'];events=r['verification_events'];n=config['output_tokens']-1
                    if model.startswith('ifm-') and setting in (str(q),str(h),f'{q}:{h}'):
                        legacy_path=ROOT/'results/ifm_moe_suite_20261127'/model.removeprefix('ifm-')/'full'/dataset/directory.name/path.name
                        old=read_json(legacy_path)
                        assert old['input_ids']==r['input_ids'] and old['token_ids']==r['token_ids']
                        assert old['verification_events']==events,'Unchanged MoE readout trajectory differs from prior run'
                        moe_legacy_checks+=1
                    assert c['final_verifications']==len(events)==n
                    assert [e['index'] for e in events]==list(range(1,n+1))
                    assert [e['prediction'] for e in events]==r['token_ids'][1:]
                    assert c['x1_accepted']==sum(e['first']==e['prediction'] for e in events)
                    assert c['x1_rejected']==n-c['x1_accepted']
                    assert c['x2_accepted']==sum(e['first']!=e['prediction'] and e['second']==e['prediction'] for e in events)
                    assert c['x2_available_after_x1_fail']==sum(e['first']!=e['prediction'] and e['second'] is not None for e in events)
                    assert c['x2_accepted']+c['x2_rejected']==c['x2_available_after_x1_fail']
                    assert c['started_branches']==c['discarded_branches']
                    eos=r['first_eos_output_token'];pre=[e for e in events if eos is None or e['index']<eos]
                    assert len(pre)==r['pre_eos_verifications']
                    assert r['pre_eos_x1_accepted']==sum(e['first']==e['prediction'] for e in pre)
                    assert r['pre_eos_x2_accepted']==sum(e['first']!=e['prediction'] and e['second']==e['prediction'] for e in pre)
                    hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
                    grouped[setting].append(r);records[setting].append(r);sample_results[setting]=r
                    traces.append(dict(model=model,sample_id=r['sample_id'],setting=setting,token_ids=r['token_ids'],
                        ar_spec_exact=r['ar_spec_exact'],counts=c,first_eos_output_token=eos,verification_events=events))
                if all(r['ar_spec_exact'] for r in sample_results.values()):
                    for a,b in ((q,h),(h,t)):
                        one=sample_results[str(a)]['verification_events'];two=sample_results[str(b)]['verification_events']
                        dual=sample_results[f'{a}:{b}']['verification_events']
                        for x,y,z in zip(one,two,dual):
                            assert x['first']==z['first']
                            assert z['second']==(y['first'] if x['first']!=y['first'] else None)
            for setting,rs in grouped.items():rows.append(aggregate(model,dataset,setting,rs))
        for setting,rs in records.items():rows.append(aggregate(model,'all',setting,rs))
    measured=[r for r in rows if r['dataset']!='all']
    audit=dict(structural_checks_passed=True,baseline_requests=baseline_count,
        speculative_requests=sum(r['requests'] for r in measured),ar_exact=sum(r['ar_exact'] for r in measured),
        native_dense_ar_requests=sum(c['requests'] for c in controls.values()),
        native_dense_ar_exact=sum(c['exact'] for c in controls.values()),
        matched_single_dual_predictions=True,moe_legacy_identical_event_requests=moe_legacy_checks,source_sha256=hashes)
    audit['self_ar_all_exact']=audit['ar_exact']==audit['speculative_requests']
    write_json(destination/'summary.json',dict(config=config,protocols=protocols,rows=rows,audit=audit))
    write_json(destination/'native_dense_controls.json',controls)
    sources={}
    for protocol in protocols.values():
        for name,expected in protocol['adapter_sha256'].items():
            content=(ROOT/name).read_bytes();assert hashlib.sha256(content).hexdigest()==expected
            sources[name]=dict(sha256=expected,source=content.decode())
    write_json(destination/'adapter_sources.json',sources)
    with (destination/'requests.jsonl').open('w') as stream:
        for trace in traces:stream.write(json.dumps(trace,ensure_ascii=False,separators=(',',':'))+'\n')
    with (destination/'acceptance.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    all_rows={(r['model'],r['setting']):r for r in rows if r['dataset']=='all'}
    lines=['# Dense / MoE：加深 LoopSpec 草稿的接收率','',
        '三个 dense 模型与四个 IFM MoE 模型，沿用各自已固定的权重、完整循环深度、精度和提示词。'
        'GSM8K、MATH-500、HumanEval 各前 5 题，batch=1、greedy、每题固定输出 128 token。'
        '同一模型所有草稿深度都与相同无 draft 全深度 AR 比较；首个 prefill token 不计入验证分母。','',
        '本轮测试三个草稿采样时机。表中单草稿格子标明第几次循环后采样及接收率；双草稿格子分别标明 x1、x2 的采样时机及联合接收率。'
        '只移动草稿采样时机；完整验证的循环次数、权重和采样规则保持一致。循环次数不等于包含 prelude/coda 后的总计算量。','',
        '| 模型 | 类型 | 完整验证 | 较浅单草稿 | 中间单草稿 | 较深单草稿 | 原双草稿 | 加深后双草稿 | 联合变化 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    overview=[]
    for model in config['models']:
        p=protocols[model];depth=p['total_depth'];q,h,t=depth//4,depth//2,3*depth//4
        one,two,three,old,new=[all_rows[model,s] for s in (str(q),str(h),str(t),f'{q}:{h}',f'{h}:{t}')]
        delta=100*(new['combined_acceptance']-old['combined_acceptance'])
        line=f"| {model} | {'MoE' if p['moe'] else 'dense'} | 第{depth}次循环后 | 第{q}次循环后采样：{one['x1_acceptance']:.2%} | 第{h}次循环后采样：{two['x1_acceptance']:.2%} | 第{t}次循环后采样：{three['x1_acceptance']:.2%} | x1 第{q}次、x2 第{h}次循环后采样：{old['combined_acceptance']:.2%} | x1 第{h}次、x2 第{t}次循环后采样：{new['combined_acceptance']:.2%} | {delta:+.2f} pp |"
        lines.append(line)
        overview.append(dict(model=model,total_depth=depth,quarter=one['x1_acceptance'],half=two['x1_acceptance'],
            three_quarters=three['x1_acceptance'],shallow_dual=old['combined_acceptance'],deep_dual=new['combined_acceptance'],delta_pp=delta))
    lines+=['','完整验证在第4次循环后进行的模型：原来 x1 第1次、x2 第2次循环后采样，改为 x1 第2次、x2 第3次循环后采样。'
        '完整验证在第8次循环后进行的模型：原来 x1 第2次、x2 第4次循环后采样，改为 x1 第4次、x2 第6次循环后采样。'
        '完整验证在第32次循环后进行的模型：原来 x1 第8次、x2 第16次循环后采样，改为 x1 第16次、x2 第24次循环后采样。','',
        '## 深双草稿：按数据集','',
        '| 模型 | GSM8K | MATH-500 | HumanEval | 联合命中 / 最终验证 | 截至首 EOS 联合 | 自身 AR 完整一致 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for model in config['models']:
        depth=protocols[model]['total_depth'];setting=f'{depth//2}:{3*depth//4}'
        selected={r['dataset']:r for r in rows if r['model']==model and r['setting']==setting}
        values=' | '.join(f"{selected[d]['combined_acceptance']:.2%}" for d in config['datasets'])
        total=selected['all'];pre=total['pre_eos_combined_acceptance']
        lines.append(f"| {model} | {values} | {total['combined_hits']}/{total['verifications']} | {pre:.2%} | {total['ar_exact']}/{total['requests']} |")
    lines+=['','## 执行路径与校验','',
        '这些是实际投机运行结果：草稿产生子分支，最终 target 先验证 x1、再验证不同的 x2，'
        '命中复用在途计算，失败丢弃错误后代。未修改 LoopSpec 的 `continue_pipelined` 分支选择代码，'
        '新增本地显式采样循环配置，推进步长取完整验证、x1、x2 循环次数的最大公约数；支持在第2次与第3次、'
        '第4次与第6次、或第16次与第24次循环后分别采样两个草稿。'
        'lane 逐个计算，使验证与自身 AR 的算子形状一致；不报告服务吞吐量或加速比。','',
        'Dense 使用原始 checkpoint 的模型层、norm、注入和注意力实现；Ouro FP16/eager attention，'
        'Huginn BF16/原生 SDPA、统一绝对位置初态库。MoE 保留此前的官方类、BF16、原生 RMSNorm CUDA、'
        'PyTorch SDPA 和官方 sequential expert GEMM。各循环层和 coda 读出深度分别维护独立 KV。','',
        f"同轮 {audit['baseline_requests']} 条 AR 与 {audit['speculative_requests']} 条投机请求，"
        f"其中 {audit['ar_exact']} 条投机序列与自身 AR 完整一致。额外执行三个 dense 模型的原始完整 forward、"
        f"无 draft、128-token 全序列控制：{audit['native_dense_ar_exact']}/{audit['native_dense_ar_requests']} 一致。"
        'MoE 的全部 AR 序列要求与上一轮相同模型、输入、128-token 结果一致，并保留官方 BF16 整段前缀辅助核对。','',
        '旧 dense SGLang 性能路径与本轮串行原生层适配的运算形状不同；本轮自身一致性不表示旧 Huginn '
        '服务路径的数值差异已被修复。前表的深度变化只在本轮同模型、同轨迹下比较；'
        '不同模型的目标轨迹、tokenizer、精度和训练不同，不将差异单独归因于 MoE。'
        '固定长度统计包含 EOS 后的输出，同时提供截至首个 EOS（含 EOS 决策）的计数；不评估任务正确率。','',
        '## 复现','',
        '准备已有 dense/MoE 权重及项目内环境后，source `scripts/ifm_env.sh`，'
        '运行 `.venvs/tools/bin/python scripts/run_deeper_draft.py`；默认使用 GPU 0–7，先运行每模型 8-token pilot，'
        '全部设置与自身 AR 一致后运行正式数据集。正式结果会复查完整 dense 原始 AR 并生成报告。','',
        '[计数与协议](benchmarks/deeper_draft_20261127/summary.json)、'
        '[CSV](benchmarks/deeper_draft_20261127/acceptance.csv)、'
        '[逐请求 token 与事件](benchmarks/deeper_draft_20261127/requests.jsonl)、'
        '[Dense 完整原始 AR 对照](benchmarks/deeper_draft_20261127/native_dense_controls.json)、'
        '[测量源码快照](benchmarks/deeper_draft_20261127/adapter_sources.json)。','']
    (ROOT/'docs/deeper_draft_acceptance.md').write_text('\n'.join(lines))
    from bench.a800_report import REPORT,markers,update_section
    begin,end=markers('deeper_draft');text=REPORT.read_text()
    if begin not in text:
        offset=text.index('<details>');REPORT.write_text(text[:offset]+begin+'\n\n'+end+'\n\n'+text[offset:])
    body=['# Dense / MoE 加深草稿接收率','',
        '同轮测试三个 dense、四个 MoE 模型，每数据集 5 题、128 token、greedy。'
        '完整验证的循环次数不变，将两个草稿的采样时机移到更后的循环；lane 逐个执行，只报告接收率。'
        '表中“第N次”均表示第N次循环后采样。','',
        '| 模型 | 完整验证 | 原草稿采样时机 | 原联合接收率 | 加深后草稿采样时机 | 加深后联合接收率 | 变化 |',
        '| --- | --- | --- | ---: | --- | ---: | ---: |']
    for r in overview:
        depth=r['total_depth']
        body.append(f"| {r['model']} | 第{depth}次循环后 | x1 第{depth//4}次、x2 第{depth//2}次循环后采样 | {r['shallow_dual']:.2%} | x1 第{depth//2}次、x2 第{3*depth//4}次循环后采样 | {r['deep_dual']:.2%} | {r['delta_pp']:+.2f} pp |")
    body+=['',f"{audit['ar_exact']}/{audit['speculative_requests']} 条投机序列与自身 AR 完全一致，"
        f"Dense 原始完整 forward 控制 {audit['native_dense_ar_exact']}/{audit['native_dense_ar_requests']} 一致。",
        '', '[各深度、数据集计数及执行口径](deeper_draft_acceptance.md)。']
    update_section('deeper_draft','\n'.join(body))
    print(json.dumps(dict(overview=overview,audit={k:v for k,v in audit.items() if k!='source_sha256'}),indent=2))


def aggregate(model,dataset,setting,records):
    n=sum(r['counts']['final_verifications'] for r in records)
    one=sum(r['counts']['x1_accepted'] for r in records);two=sum(r['counts']['x2_accepted'] for r in records)
    pre=sum(r['pre_eos_verifications'] for r in records)
    pre_one=sum(r['pre_eos_x1_accepted'] for r in records);pre_two=sum(r['pre_eos_x2_accepted'] for r in records)
    return dict(model=model,dataset=dataset,setting=setting,requests=len(records),verifications=n,
        x1_accepted=one,x2_accepted=two,x1_acceptance=one/n,combined_hits=one+two,combined_acceptance=(one+two)/n,
        x2_rescue_given_x1_failure=two/(n-one) if n>one else None,
        pre_eos_verifications=pre,pre_eos_x1_accepted=pre_one,pre_eos_x2_accepted=pre_two,
        pre_eos_combined_acceptance=(pre_one+pre_two)/pre if pre else None,
        ar_exact=sum(r['ar_spec_exact'] for r in records),eos_requests=sum(r['first_eos_output_token'] is not None for r in records))


if __name__=='__main__':main()
