# 第四轮：生成门控减少开销，但还没有超过强基线

代码 `1243871da7c0037afd7feff4e18abb5fa7478abb`。Ouro-1.4B/2.6B 使用 FP16，Huginn 使用 BF16。
四条手写开发输入，每请求 128 输出 token；同卡同执行器内每臂一次，共用全深度 SGLang AR。
Ouro-1.4B 测 B1/B64，其余两个模型只做 B64 精简筛选。**不是冻结 mixed64 成绩**。
共 32 个臂全部逐 token 匹配 AR，计算守恒和门控动作计数核验通过，没有 OOM 或运行失败。

## B64 同轮结果

| 控制 | Ouro-1.4B | Ouro-2.6B | Huginn-3.5B |
|---|---:|---:|---:|
| AR | 1.000× | 1.000× | **1.000×** |
| LoopCache M1 | **2.539×** | **2.760×** | 0.824× |
| 原 LoopFill N8 | 1.246× | 1.763× | 0.854× |
| 原全局驻留剪枝 N4 | 1.216× | 1.652× | 0.814× |
| 固定 Top-1 生成，N4 | 1.519× | 1.864× | 0.911× |
| Margin 门控，N4 | 1.489× | 1.839× | 0.893× |
| Margin + Wait，N4 | 1.523× | 1.881× | 0.860× |

精简控制里的 LoopCache M1 不是每个模型的最强对手；例如原 mixed64 Huginn B64 的强对手是
草稿深度 8 的 WaveFront。这一轮 LoopCache 使用 Ouro 深度 1 / Huginn 深度 4。
当前候选已经落后同轮对照或 AR，足以停止其正式矩阵晋升，但不能把本表称作完整 SOTA 比较。

Ouro-1.4B 额外控制：Margin 使用逐请求预算为 1.499×；只做 Wait 为 1.195×；
固定较深检查点 R2 的双/单分支分别为 1.011× / 1.213×。
一次计时下 1.523× 与 1.519× 的约 0.23% 差距不能视为联合门控的稳定收益。

## 低 batch 与实际计算

B1 原 LoopFill N16 为 3.742×，原全局剪枝 N16 为 3.602×；固定单分支、Margin、
联合门控分别为 3.493×、3.488×、3.336×，固定 R2 读出为 2.294×。
因此不能用这一轮的大 batch 改动替换低 batch 默认路径。

Ouro-1.4B 的固定单分支相比原全局 N4，提高吞吐约 24.9%，但计算行仅从 5.051 降到
4.963 / 解码 token。门控还改变了候选创建、requery、读出和每次前向的形状，
不能把全部收益解释成节省 core cell。与 M1 的 4.193 行仍有差距。

Huginn 固定单分支的计算行从 45.189 降到 44.008，仍比完整 AR 的 32 高 37.5%；
相应吞吐也没有超过 AR。联合门控反而增加到 45.646，说明浅层置信度阈值不能跨模型直接保证收益。
完整 Extend/Fork/Wait 分深度计数保存在 [generation_actions.csv](generation_actions.csv)。

![生成门控开发对照](speedup.svg)

## 下一项隔离检查

保留本轮负结果，原基线和 mixed64 冻结输入保持不变。Ouro 的晚读出退化不能直接推断到
32 层循环的 Huginn；下一项只测 Huginn R8 单分支，并把有/无 suffix 候选分开，
同卡加入深度 8 的 WaveFront 与 CopyLoop。这可区分更成熟读出、额外候选和置信度处理的成本，
不预设其会加速。仅在开发证据足够时才扩大到完整 mixed64 验收。

该独立检查现已完成：[Huginn R8 结果](../20261203-huginn-deep-control/README.md)。
无 suffix 的 R8 单分支为 1.302×，加入 suffix 降为 0.990×，两者仍未超过同轮 WaveFront 的 1.407×。

[全模型指标](all_metrics.csv) · [32 臂核验](all_audit.json) · [重建脚本](summarize.py) ·
[Ouro-1.4B B1](b1.json.gz) · [Ouro-1.4B B64](b64.json.gz) ·
[Ouro-2.6B B64](crossmodel/ouro-2.6b.json.gz) · [Huginn B64](crossmodel/huginn-3.5b.json.gz)
