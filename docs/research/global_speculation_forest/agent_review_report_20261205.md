# Global Speculation Forest：近期算法与实验审查报告

**报告时间：** 2026-12-05 00:25（Asia/Shanghai）
**用途：** 交给其他 Agent 独立复核算法是否合理、结果是否可以归因，以及下一步是否值得进入固定 64 次验收。
**当前结论：** Huginn 的动态负载候选已经在部分面板和 batch 档位超过同轮基线；Ouro 尚未超过强基线；“全模型、全档位 SOTA”目标仍未完成。

## 1. 固定测试契约

所有正式候选都基于同一份冻结输入和执行计划：

- 冻结输入 SHA：`1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc`。
- 每个模型、草稿深度、面板在 B=1/2/4/8/16/32/64 合计 64 次批推理，而不是每个 batch 64 道题。
- 历史面板配额为 `10/9/9/9/9/9/9`，独立面板配额为 `10/10/10/10/9/9/6`。
- 每个请求输出 128 token；每个方法和每组只计时一次；warmup 4 次不计入。
- 所有方法共享同卡、同输入、同物理 arena 的全深度 SGLang AR；不额外跑 HuggingFace AR。
- 正式候选与九个统一基线比较：WaveFront、LoopSpec、LoopSpec dual、CopyLoop、LoopCache M1/M2/M3、LoopFill、PackLoop。
- 输出必须逐 token 与同轮 AR 核对。失败必须保留原始信号，区分 CUDA OOM、KV 容量拒绝、预检拒绝、进程信号和输入缺失；失败档不填 0×，也不降低 batch 替代。

因此报告中的“超过基线”默认只表示：同一模型、草稿标签、面板、输入计划、GPU 和执行配置下，候选相对同轮最强九基线超过。不能把不同 draft、不同 GPU、不同候选或不同输入开发集拼成一条曲线。

## 2. 主算法：Global Speculation Forest

原始思路归档在 [Loop_Global_Speculation_Forest.md](Loop_Global_Speculation_Forest.md)，深度和宽度扩展归档在 [Loop_Depth_Breadth_Forest_Research.md](Loop_Depth_Breadth_Forest_Research.md)。算法把每个请求的投机树放入一个逻辑 Forest，在每个调度窗口联合决定：

1. 每个请求保留多少候选；
2. 哪些候选继续推进、暂停、恢复或释放；
3. 后缀分支是否值得继续物化；
4. 在全局候选预算、KV 容量和物理执行形状下，如何把候选映射到 SGLang 的共享执行批次。

实现入口复用现有 SGLang `ModelRunner` 兼容路径和 `Runtime.BatchPolicy`，保留 LoopFill 的候选生成、浅层读出、后缀检索和精确提交语义。Forest 只改变候选驻留和执行分配，完整 target 仍然负责最终提交。

当前主要候选 `load_single16_middle12_copy8_quiet_metadata` 的逻辑是：

- 活跃请求数较低时保留 N16/Q4；
- 中等活跃数时使用 N12/Q4；
- 高负载时收缩到 N3、单分支并关闭后缀检索；
- Forest 的读出检查点保持 Huginn 的 R8/R16/R24；
- 在已验证的 Huginn 共享 coda 路径上使用 metadata/quiet 执行，减少重复构建执行映射的主机开销。

这里的 N16/N12/N3 是一个在线负载策略，不是把 LoopFill 的 N=8/16/32/64 消融结果直接拼接。动态策略真正改变的是活跃 batch 中的候选预算和执行模式。

## 3. 已有 GPU 结果

### 3.1 Huginn-3.5B，d8，historical：完整 64 次

报告目录：[20261204-huginn-middle12-b8](experiments/20261204-huginn-middle12-b8/README.md)。704 个计时臂全部匹配共同 AR，无 OOM、中断或重复。候选相对同轮最强基线如下：

| Batch | Forest token/s | 相对同轮最强基线 | 相对 AR |
|---:|---:|---:|---:|
| 1 | 19.923 | +16.25% | 4.554× |
| 2 | 40.523 | +13.97% | 4.732× |
| 4 | 79.898 | +13.59% | 4.637× |
| 8 | 149.250 | +12.00% | 4.299× |
| 16 | 203.594 | +0.45% | 2.900× |
| 32 | 372.357 | +4.86% | 2.649× |
| 64 | 494.001 | +2.12% | 1.742× |

B16 的优势接近单次测速噪声，不能单独称为稳定领先。该表只证明 d8 historical 面板中的这一候选表现，不能外推到 d4、独立面板或其他模型。

### 3.2 Huginn-3.5B，d8，independent：完整 64 次

本报告生成时远端状态已经是 `complete`，64/64 组接受，GPU6 进程已退出。完整 HTML、CSV、逐组数据和收据在 [independent64](experiments/20261204-huginn-middle12-independent64/README.md)。结果为：

| Batch | 组数 | Forest token/s | 相对同轮最强基线 | 相对 AR |
|---:|---:|---:|---:|---:|
| 1 | 10 | 23.325 | +9.58% | 5.315× |
| 2 | 10 | 41.746 | +20.20% | 4.870× |
| 4 | 10 | 63.816 | +19.74% | 3.702× |
| 8 | 10 | 114.011 | +14.96% | 3.389× |
| 16 | 9 | 178.507 | +4.60% | 2.660× |
| 32 | 9 | 287.802 | +10.59% | 2.196× |
| 64 | 6 | 358.794 | +5.51% | 1.453× |

B1 已在完整终态索引中审计；最强基线为 CopyLoop，Forest 相对其为 1.0958×。

### 3.3 Huginn-3.5B，d4，historical：完整 64 次

报告目录：[d4 historical](experiments/20261204-huginn-middle12-d4-historical64/README.md)。远端终态已经确认 64/64 组、704 个计时臂全部接受，逐 token 匹配共同 AR，无 OOM、中断或重复：

| Batch | 组数 | Forest token/s | 相对同轮最强基线 | 相对 AR |
|---:|---:|---:|---:|---:|
| 1 | 10 | 19.907 | +21.39% | 4.550× |
| 2 | 9 | 40.372 | +21.98% | 4.714× |
| 4 | 9 | 80.085 | +26.44% | 4.646× |
| 8 | 9 | 148.062 | +44.61% | 4.242× |
| 16 | 9 | 204.943 | +31.01% | 2.915× |
| 32 | 9 | 375.241 | +65.64% | 2.648× |
| 64 | 9 | 492.027 | +77.26% | 1.729× |

这些优势只是在 d4 对手配置下的同标签比较；Forest 自身仍使用 R8/R16/R24。d8 historical 同候选 B64 只有 +2.12%，所以不能把 d4 的 +77.26% 当成跨 draft 算法提升。d4 independent 仍在 GPU7 继续，不能用 historical 结果替代它。

### 3.4 Ouro-1.4B，d1，historical：完整主面板但 Forest 未胜出

报告目录：[Ouro 主面板](experiments/20261204-frozen64-ouro14-d1-historical/README.md)。Forest 在七档都低于同轮最强基线：

| Batch | Forest token/s | 相对同轮最强基线 |
|---:|---:|---:|
| 1 | 36.103 | 0.964× |
| 2 | 69.118 | 0.953× |
| 4 | 113.379 | 0.823× |
| 8 | 215.774 | 0.850× |
| 16 | 398.426 | 0.876× |
| 32 | 692.265 | 0.932× |
| 64 | 1017.129 | 0.922× |

这组结果是当前最重要的反证：仅有全局置信度剪枝和 Forest 管理，无法在 Ouro 上同时解决树管理、读出和物理执行布局成本。

## 4. 已尝试方向与结论

### 4.1 固定 N 缩小或活跃数分档

LoopFill 已经显示高 batch 下增大 N 会恶化吞吐，因此尝试了 N16/N12/N3 的活跃数分档。Huginn d8 两个面板的高 batch 结果支持该方向，但 Ouro 主面板没有支持。早期 active-band 开发集也显示 B64 只从 498.98 提升到 500.16，仍未超过 LoopFill 或强基线；B1 新策略 27.13，低于 CopyLoop 29.50。

结论：负载分档是必要的候选机制，但固定阈值不能作为普适算法；必须和模型、draft 深度、coda 缓存和执行布局一起验证。

### 4.2 跨请求 target 反馈排序

实现了按检查点、Top-2 排名和分数区间共享 target 命中统计的反馈控制，并做了 raw/shared/request/equal-quota 对照。CPU 共 30 种合成场景，真实 tiny Ouro 也做了 KV 和输出检查。共享反馈在六类场景都没有减少 core，暂未进入 GPU。

证据：[target feedback CPU 报告](experiments/20261204-target-feedback-cpu/README.md)。

结论：反馈统计的因果边界和冲突处理是正确的，但“统计更准确”没有转化为执行量或端到端速度收益。

### 4.3 正置信度阈值、条件读出、延后窗口

正阈值在 B1 减少了计算行，但 core 不变；B4/B64 反而有轻微回退。条件读出省掉了策略层 Top-K 请求，但 coda 和 LM head 为保留后代仍然执行，吞吐没有提升。CPU cadence 控制在完全正确的 draft 下也没有减少 core，出现拒绝时还会增加工作。

证据：[positive confidence](experiments/20261204-positive-confidence/README.md)、[conditional feedback](experiments/20261204-conditional-feedback/README.md)、[window cadence](experiments/20261204-window-cadence-cpu/README.md)。

结论：不能把“少请求读出”“少候选”“少逻辑行”直接等同于少 GPU 时间。

### 4.4 单路径和归一化读出控制

Ouro 的单路径控制隔离了 Forest 管理成本与读出成本：

- unit readout 在 B32 为 520.826 token/s，相对 M1 高 6.20%；在 B64 为 878.402，相对 M1 低 4.27%。
- linear split 在 B64 为 953.141，相对同轮 M1 高 2.37%；但 B1 只有 25.365，低于 LoopFill16 的 37.853。
- 互斥分支在 B64 少 11.59% 计算行，但 core 增加，吞吐仍比 M1 低 8.31%。

证据：[unit readout](experiments/20261204-unit-readout/README.md)、[unary specialization](experiments/20261204-unary-specialization/README.md)、[exclusive early](experiments/20261204-exclusive-early/README.md)。

结论：高 batch 的主要机会很可能在物理执行和读出路径；单路径特化有价值，但不能直接替代跨 batch 算法，低 batch 还会明显落后 LoopFill。

### 4.5 融合读出 kernel 与相对 logit gap

完整词表融合读出 microbenchmark 约 3.30×，但真实模型开发对照在 B1/B8/B64 分别为 −1.50%/+0.48%/−3.32%，且后续 18 个边界条件中 10 个出现 ID/概率契约差异，6 个整块 `-inf` 条件产生非法概率。因此不能当作通用 legacy 替换。

当前新增的 `RelativeGapTop2` 是另一种明确的新算法：用 native argmax 作为第一候选，在原始 logits 上选第二候选，以两候选 logit 差的 sigmoid 作为相对分数，跳过完整词表 softmax。它不改变 target 选择，但会改变 Forest 候选排序，特别是在下溢和并列条件下；这属于算法行为变化，不能归咎为 kernel 数值漂移。

当前状态：

- 代码提交：`ef8ebb267ab172f240a24e716d774b22f08e633d`（本报告提交后继续推送）；
- 47 项干净快照测试通过；覆盖 CPU executor、真实 tiny Ouro KV、并列/极值、旧两参数 callback 兼容、异常恢复和研究入口拒绝；
- 尚无 A800 速度结果，因此不能称为加速或 SOTA；
- 计划只在 Ouro-1.4B/d1/historical 的原 slot0、B1/B16/B64 做有限对照，排在现有 d4 队列之后。

实现文件：[readout_gap.py](../../../../bench/recurrent/readout_gap.py)、[run_ouro_gap_controls.py](../../../../scripts/run_ouro_gap_controls.py)。

## 5. 当前最可信的解释

现有证据支持以下分解，但还没有完整 kernel 归因：

1. 高 batch 时，固定 N 的投机树会为低价值分支支付大量行和 KV 成本；跨请求预算分配能改善 Huginn 的执行形状。
2. Huginn 的共享 coda、metadata quiet 执行和 N16/N12/N3 负载规则共同贡献了当前优势，不能把全部收益归因于 Forest 排序。
3. Ouro 没有同样的共享 coda 路径，且单路径、读出和树管理成本更显著，所以 Huginn 结果不能直接迁移。
4. 降低候选数量或策略层 readout 次数，若没有减少实际 coda/LM-head/attention 行，就不一定减少端到端时间。
5. B1 需要保持完整候选质量和低管理开销；高 batch 需要优先减少无效行和物理打包成本。这是同一个静态 N 难以同时满足两端的原因。

## 6. 给审查 Agent 的重点问题

请独立检查以下问题，并将结论分为“代码等价”“数值差异”“算法行为变化”“尚无证据”：

1. `ForestController.prepare()` 的全局预算是否保持祖先闭包、每请求根节点推进和 target 精确提交？
2. N16/N12/N3 切换是否真的改变了 GPU 物理工作，还是只改变 Python 侧 metadata/策略计数？
3. Huginn 的 shared-coda 和 metadata quiet 路径是否让对照包含了公共执行优化；若是，应把算法收益与底座收益分开报告。
4. d4 与 d8 的比较是否被错误拼接？d4 大幅领先是否只是同 draft 标签下基线变慢？
5. PackLoop 的部分成本跨 GPU 转移或使用近似时，报告是否明确标注了“调度输入近似”，而没有把它称为新卡校准？
6. `RelativeGapTop2` 在 native argmax、Top-2 并列、下溢、`-inf` 和 BF16/FP16 条件下是否有清晰的行为域；是否应该在排序歧义时回退 legacy？
7. 现有开发实验是否错误地把“少计算行”“少策略读出”“gamma 变大”当成端到端加速？
8. 是否还有任何失败档被填成 0×、降 batch 替代、或把旧候选数据拼入新候选曲线？
9. 在推进新的 64 次确认前，Ouro gap 候选是否必须先通过 B1/B16/B64 的同卡对照，并与 LoopFill、M1、PackLoop 同时测量？

## 7. 审查入口和当前缺项

- 总索引：[experiments/index.html](experiments/index.html)
- 统一研究记录：[README.md](README.md)
- Huginn d8 historical 完整结果：[middle12-b8](experiments/20261204-huginn-middle12-b8/report.html)
- Huginn d8 independent 完整结果：[independent64](experiments/20261204-huginn-middle12-independent64/report.html)
- Huginn d4 historical 当前部分结果：[d4 historical](experiments/20261204-huginn-middle12-d4-historical64/report.html)
- Ouro 完整主面板：[Ouro d1 historical](experiments/20261204-frozen64-ouro14-d1-historical/report.html)
- 机制负结果入口：[target feedback](experiments/20261204-target-feedback-cpu/report.html)、[positive confidence](experiments/20261204-positive-confidence/report.html)、[unit readout](experiments/20261204-unit-readout/report.html)、[readout regressions](experiments/20261204-readout-regressions/README.md)

尚未完成的要求是：Ouro-2.6B 和 Huginn 其他 draft/面板的全量候选确认；Ouro gap 候选的 A800 对照；d4 independent 的剩余 10 组；以及在所有模型和所有档位都超过当前强基线。当前报告是审查材料，不是目标完成声明。
