"""Publish controlled Huginn depth-maturity findings with prompt-level uncertainty."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import read_json, write_json
from bench.a800_report import REPORT, markers, update_section

BASE = ROOT/"results/depth_maturity_20261126/full"
DEST = ROOT/"docs/benchmarks/depth_maturity_20261126"
POLICIES = ("aligned","deep_v","deep_k","deep_kv")
DEPTHS = (1,2,4,8,16,32)


def mean_ci(values):
    import numpy as np
    x=np.asarray(values,dtype=float)
    rng=np.random.default_rng(314159)
    bootstrap=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()),ci95=[float(v) for v in np.quantile(bootstrap,[.025,.975])])


def main():
    import numpy as np
    records,controls,source_hashes,statuses=[],Counter(),{},[]
    for label,count in (("gsm8k_0",6),("gsm8k_6",6),("math500_0",5),("humaneval_0",5)):
        directory=BASE/label
        status=read_json(directory/"status.json")
        assert status["status"]=="ok" and status["samples"]==count and status["positions"]==63
        assert status["evaluated_positions"]==count*63
        assert status["controls"]["target_reference_checked"]==status["controls"]["target_reference_matches"]
        assert status["controls"]["aligned_final_matches"]==count*63
        assert status["controls"]["native_cache_replay_positions"]==count
        assert status["controls"]["shallow_readout_direct_checks"]==count*12
        for filename,sha in status["scripts_sha256"].items():
            assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==sha,(label,filename)
        controls.update(status["controls"])
        raw=directory/"positions.jsonl"
        rows=[json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
        assert len(rows)==count*63
        assert {(r["sample_id"],r["offset"]) for r in rows}=={(sid,i) for sid in status["sample_ids"] for i in range(63)}
        assert all(r["dataset"]==status["dataset"] and r["model"]=="huginn-3.5b" for r in rows)
        source_hashes[str(raw.relative_to(ROOT))]=hashlib.sha256(raw.read_bytes()).hexdigest()
        records.extend(rows);statuses.append(status)
    assert len(records)==1386 and len({(r["sample_id"],r["offset"]) for r in records})==1386
    assert controls["target_reference_matches"]==controls["target_reference_checked"]==945
    prompts=defaultdict(list)
    for r in records:
        prompts[r["sample_id"]].append(r)
        assert r["predictions"]["aligned"]["32"]==r["target_token"]
        assert all(abs(r["maturity"]["32"][c]-1)<1e-5 for c in ("q","k","v"))
    assert len(prompts)==22
    per_prompt=[]
    for sid,rows in sorted(prompts.items()):
        assert len(rows)==63
        for depth in DEPTHS:
            key=str(depth)
            item=dict(sample_id=sid,dataset=rows[0]["dataset"],depth=depth,positions=63)
            item["cosine"]={c:sum(r["maturity"][key][c] for r in rows)/63 for c in ("q","k","v")}
            item["accepted"]={p:sum(r["predictions"][p][key]==r["target_token"] for r in rows)
                              for p in POLICIES if key in rows[0]["predictions"][p]}
            item["paired_vs_aligned"]={p:dict(
                gained=sum(r["predictions"][p][key]==r["target_token"] and r["predictions"]["aligned"][key]!=r["target_token"] for r in rows),
                lost=sum(r["predictions"][p][key]!=r["target_token"] and r["predictions"]["aligned"][key]==r["target_token"] for r in rows))
                for p in POLICIES[1:] if key in rows[0]["predictions"][p]}
            per_prompt.append(item)
    summary=[]
    for dataset in ("gsm8k","math500","humaneval","all"):
        for depth in DEPTHS:
            sample=[r for r in per_prompt if r["depth"]==depth and (dataset=="all" or r["dataset"]==dataset)]
            item=dict(dataset=dataset,depth=depth,prompts=len(sample),positions=len(sample)*63)
            item["cosine"]={c:mean_ci([r["cosine"][c] for r in sample]) for c in ("q","k","v")}
            item["q_minus_v"]=mean_ci([r["cosine"]["q"]-r["cosine"]["v"] for r in sample])
            item["k_minus_v"]=mean_ci([r["cosine"]["k"]-r["cosine"]["v"] for r in sample])
            item["q_k_above_v_prompts"]=sum(r["cosine"]["q"]>r["cosine"]["v"] and r["cosine"]["k"]>r["cosine"]["v"] for r in sample)
            item["agreement"]={p:{**mean_ci([r["accepted"][p]/63 for r in sample]),
                "matches":sum(r["accepted"][p] for r in sample)} for p in sample[0]["accepted"]}
            item["paired_delta"]={p:{**mean_ci([(r["accepted"][p]-r["accepted"]["aligned"])/63 for r in sample]),
                "gained":sum(r["paired_vs_aligned"][p]["gained"] for r in sample),
                "lost":sum(r["paired_vs_aligned"][p]["lost"] for r in sample),
                "improved_prompts":sum(r["accepted"][p]>r["accepted"]["aligned"] for r in sample)}
                for p in sample[0]["paired_vs_aligned"]}
            summary.append(item)
    environment=json.loads(subprocess.check_output([str(ROOT/'.venvs/wfd/bin/python'),'-c',
        'import json,importlib.metadata as m;print(json.dumps({p:m.version(p) for p in ("torch","transformers","triton")}))'],text=True))
    audit=dict(all_checks_passed=True,positions=1386,prompts=22,positions_per_prompt=63,
        datasets=dict(Counter(rows[0]["dataset"] for rows in prompts.values())),controls=dict(controls),
        raw_file_sha256=source_hashes,run_statuses=statuses,environment=environment,
        original_reference_trajectory_reproduced=945,new_gsm8k_target_positions=441,
        gsm8k_panel_sha256=hashlib.sha256((ROOT/"data/loopspec_bench/depth_probe_gsm8k12.json").read_bytes()).hexdigest(),
        original_fixed_panel_sha256=hashlib.sha256((ROOT/"data/loopspec_bench/fixed_samples_with_humaneval.json").read_bytes()).hexdigest(),
        uncertainty="10,000 paired prompt bootstrap resamples, seed 314159; token positions are not independent",
        initial_bank_capacity=2048,initial_bank_seed=20261125,dtype="bfloat16",model="huginn-3.5b",target_recurrences=32,
        metrics="Q/K after additive bias and RoPE; cosine across each attention head's feature axis then mean over 55 heads, 4 core layers, 63 generated input positions, and prompts",
        scope="Mechanism only; single-token teacher-forced target prefixes, no latent carry, no free-running speculative speed benchmark; not the paper's exact prompts or RNG convention")
    result=dict(summary=summary,per_prompt=per_prompt,audit=audit)
    DEST.mkdir(parents=True,exist_ok=True)
    write_json(DEST/'summary.json',result)
    write_json(DEST/'audit.json',audit)
    csv_rows=[]
    for r in summary:
        row={k:r[k] for k in ('dataset','depth','prompts','positions')}
        row.update({f'{c}_cosine':r['cosine'][c]['mean'] for c in ('q','k','v')})
        for p,a in r['agreement'].items():
            row[p+'_matches']=a['matches'];row[p+'_agreement']=a['mean']
        for p,a in r['paired_delta'].items():
            row[p+'_delta']=a['mean'];row[p+'_delta_ci95_low']=a['ci95'][0];row[p+'_delta_ci95_high']=a['ci95'][1]
        csv_rows.append(row)
    fields=list(dict.fromkeys(k for r in csv_rows for k in r))
    with (DEST/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(csv_rows)
    plot(summary)
    markdown=render_report(result)
    (ROOT/'docs/depth_maturity_probe.md').write_text(markdown)
    start,end=markers('depth_probe')
    text=REPORT.read_text()
    if start not in text:
        location=text.index('<details>')
        REPORT.write_text(text[:location]+start+'\n\n'+end+'\n\n'+text[location:])
    brief='\n\n'.join(['# 深层前缀机制实测',
        '对 Huginn 做完整模型轨迹上的 Q/K/V 成熟度与前缀通道替换对照：GSM8K 12 题、MATH-500/HumanEval 各 5 题，共 1386 个预测位置。'
        '固定输入与初始状态，只替换已验证前缀；当前 token 和未来位置不读取目标深层 K/V。',
        '本组样本复现两条定性规律：第一循环平均 Q/K/V 相似度为 0.760/0.810/0.465，22/22 题均为 Q、K 高于 V。'
        '深度 1 仅换成熟 V 将预测一致率由 48.48% 提高到 60.97%（+12.48 个百分点，按题目配对 95% CI [+9.45,+15.80]）；'
        '仅换 K 为 49.28%，未显示同等收益。',
        '[完整机制报告](depth_maturity_probe.md)、[汇总 CSV](benchmarks/depth_maturity_20261126/summary.csv)、[原始记录审计](benchmarks/depth_maturity_20261126/audit.json)。'
        '这组测量不替换性能表，也不表示已复现 DAS-Wave 加速。'])
    update_section('depth_probe',brief)
    print(json.dumps({r['dataset']:{'d1_cosine':{c:a['mean'] for c,a in r['cosine'].items()},
        'agreement':{p:a['mean'] for p,a in r['agreement'].items()},'paired_delta':r['paired_delta']}
        for r in summary if r['depth']==1},indent=2))


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    labels=dict(aligned='Aligned',deep_v='Deep V',deep_k='Deep K',deep_kv='Deep K/V')
    colors=dict(aligned='#777777',deep_v='#228833',deep_k='#4477AA',deep_kv='#AA3377')
    for column,dataset in enumerate(('gsm8k','math500','humaneval')):
        rows=[r for r in summary if r['dataset']==dataset]
        for c,color in zip(('q','k','v'),('#4477AA','#228833','#CC6677')):
            axes[0,column].plot([r['depth'] for r in rows],[r['cosine'][c]['mean'] for r in rows],marker='o',label=c.upper(),color=color)
        for p in POLICIES:
            selected=[r for r in rows if p in r['agreement'] and r['depth']<32]
            axes[1,column].plot([r['depth'] for r in selected],[100*r['agreement'][p]['mean'] for r in selected],
                marker='o',label=labels[p],color=colors[p])
        axes[0,column].set_title(dataset.upper())
        axes[0,column].set_ylim(0,1.02);axes[1,column].set_ylim(0,102)
        for row in range(2):
            axes[row,column].set_xscale('log',base=2)
            axes[row,column].set_xticks([1,2,4,8,16,32] if row==0 else [1,2,4,8,16])
            axes[row,column].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axes[row,column].set_xlabel('Recurrent depth');axes[row,column].grid(alpha=.2)
    axes[0,0].set_ylabel('Cosine to depth 32');axes[1,0].set_ylabel('Target token agreement (%)')
    axes[0,0].legend();axes[1,0].legend(fontsize=8)
    fig.suptitle('Huginn-3.5B: fixed-target-prefix channel interventions (BF16, A800)')
    for extension in ('png','pdf'):fig.savefig(DEST/f'depth_maturity.{extension}',dpi=180)
    plt.close(fig)


def render_report(result):
    index={(r['dataset'],r['depth']):r for r in result['summary']}
    all_first=index['all',1]
    delta=all_first['paired_delta']['deep_v']
    lines=['# Huginn 深度成熟度与深层前缀通道替换实测','',
        '实测日期：2026-11-26。针对 [Shallow Queries, Mature Values](https://arxiv.org/pdf/2609.34538) 的两条机制结论做独立本地验证：'
        'Q/K 是否较 V 更早接近最终循环；浅层读取已验证前缀的成熟 V 是否改善与完整目标的 token 一致率。','',
        f"**结论：本组 Huginn 样本支持两条定性规律。** 第一循环在 22/22 题上均为 Q、K 比 V 更接近最终表示。"
        f"仅换成熟 V 后，22/22 题的预测一致率提高；总体由 {100*all_first['agreement']['aligned']['mean']:.2f}% 到 "
        f"{100*all_first['agreement']['deep_v']['mean']:.2f}%，提升 {100*delta['mean']:.2f} 个百分点，"
        f"按题目配对 95% CI [{100*delta['ci95'][0]:.2f}, {100*delta['ci95'][1]:.2f}]。"
        "只换 K 的平均收益较小，配对区间跨 0。数据支持成熟 V 有独立作用，不表示可由相似度单独推导生成性能。","",
        '## 实验协议','',
        'Huginn-0125 固定 revision 与模型 SHA-256，BF16、完整 32 循环、单张 A800/进程。GSM8K test 原始前 12 题，MATH-500/HumanEval 原始前 5 题；'
        '每题完整目标 greedy 轨迹的第 1–63 个生成输入位置（预测第 2–64 个生成 token），共 22 题、1386 位置，不重复采样。'
        'GSM8K 前 5 题及另外两个数据集复现已有 HF 参考，共 945 位置；新增 GSM8K 后 7 题由相同未干预 HF 完整目标生成，共 441 位置。','',
        '所有对照固定当前输入、完整目标轨迹和绝对位置初始化库。随机状态采用 seed=20261125、容量 2048 的 FP32 截断正态缩放后转 BF16。'
        '仅替换当前输入之前的目标前缀 K/V；当前输入的 K/V 必须由该浅层计算重新产生，未来 token 不可见。Prelude/coda 前缀不替换。'
        '四对照依次为 Aligned（逐循环原 K/V）、Deep V（仅前缀 V 取第 32 循环）、Deep K、Deep K/V；均保持同一 core 层索引。','',
        'Q/K 在加性偏置和 RoPE 后测量；每个头沿 head_dim 计算与同位置、同 core 层第 32 循环的余弦相似度，再平均 55 个头、4 个 core 层、63 个位置和题目。'
        '预测一致率与当前同前缀完整目标 argmax 比较；这是单步 teacher-forced 探针，不是自由生成接受率。置信区间按题目配对 bootstrap 10000 次（seed=314159），不把相邻 token 当独立样本。','',
        '## 第一循环的 Q/K/V 成熟度','',
        '| 数据集 | 题数 / 位置 | Q 相似度 | K 相似度 | V 相似度 | Q−V（95% CI） | K−V（95% CI） | Q/K 均高于 V 的题目 |',
        '| --- | --- | ---: | ---: | ---: | --- | --- | --- |']
    for dataset in ('gsm8k','math500','humaneval','all'):
        r=index[dataset,1]
        fmt=lambda a:f"{a['mean']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}]"
        lines.append(f"| {dataset} | {r['prompts']} / {r['positions']} | {r['cosine']['q']['mean']:.3f} | {r['cosine']['k']['mean']:.3f} | {r['cosine']['v']['mean']:.3f} | {fmt(r['q_minus_v'])} | {fmt(r['k_minus_v'])} | {r['q_k_above_v_prompts']}/{r['prompts']} |")
    lines+=['','## 前缀通道干预后的单步预测一致率','',
        '| 数据集 | 草稿深度 | Aligned | Deep V | Deep K | Deep K/V | Deep V−Aligned（百分点，95% CI） |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for dataset in ('gsm8k','math500','humaneval','all'):
        for depth in DEPTHS[:-1]:
            r=index[dataset,depth];a=r['agreement'];d=r['paired_delta']['deep_v']
            cells=[dataset,str(depth)]+[f"{100*a[p]['mean']:.2f}% ({a[p]['matches']}/{r['positions']})" for p in POLICIES]
            cells.append(f"{100*d['mean']:+.2f} [{100*d['ci95'][0]:+.2f}, {100*d['ci95'][1]:+.2f}]")
            lines.append('| '+' | '.join(cells)+' |')
    lines+=['','![深度相似度与通道替换对照](benchmarks/depth_maturity_20261126/depth_maturity.png)','',
        '## 控制检查与解释范围','',
        '完整深度 Aligned 读出在 1386/1386 位置等于目标；已有 HF 参考复现 945/945；每题第一个位置还使用官方 HuginnDynamicCache 对照，共 22/22。'
        '每题在四种策略的深度 1/4/8 做直接 native forward 校验，264/264 与复用中间状态后的浅层读出一致。'
        'CPU 张量测试检查槽位映射、同 core 层约束、前缀边界、当前 K/V 保留及目标缓存不被修改。','',
        '本实验验证通道机制，未实现 carried parallel refinement，也未测 DAS-Wave 的性能或复现其加速倍率。'
        '所用提示词、位置初始化和样本集合与论文不同；只能比较定性规律，不能要求论文表格逐数一致。'
        'MATH-500/HumanEval 仅各 5 题，浅层读出不保证数学答案或程序通过率。后续更深草稿的差异可能受接近 100% 的基线限制。','',
        '## 数据与复现','',
        '[汇总 CSV](benchmarks/depth_maturity_20261126/summary.csv)、[完整统计与逐题配对结果](benchmarks/depth_maturity_20261126/summary.json)、'
        '[审计与运行源码/输入来源哈希](benchmarks/depth_maturity_20261126/audit.json)、[PDF 图](benchmarks/depth_maturity_20261126/depth_maturity.pdf)。'
        '逐位置 token 和诊断输出保留在本机 results/depth_maturity_20261126/full，模型及数据仍在项目内且忽略提交。','',
        '```bash','source scripts/project_env.sh','.venvs/tools/bin/python scripts/prepare_depth_probe_samples.py',
        'bash scripts/run_depth_maturity.sh --gpus 0,1,2,3',
        '.venvs/tools/bin/python scripts/summarize_depth_maturity.py','```','']
    return '\n'.join(lines)


if __name__=='__main__':
    main()
