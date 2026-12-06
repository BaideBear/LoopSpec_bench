# 从 LoopFill 原型到无树链：实验回顾

整理日期：2026-12-06。用途：回答“建立不同 batch 下的优势之后，具体测试了哪些思路”，并为后续论文方向审查提供证据入口。

本文根据当前仓库的机器可读结果、聚合 CSV、终态审计和实验记录整理。部分旧 README 保留了启动时的“尚未完成”叙述；有终态审计时，以终态审计和结果覆盖为准。本文没有启动新实验，也没有把不同配置的最快点拼成一条候选曲线。

## 1. 起点与总体判断

最初的正面结果来自组合原型：LoopFill 风格候选/后缀机制、按活跃请求数调整宽度与检索、R8/R16/R24 反馈、共享 coda、metadata/quiet 执行优化。

Huginn D4/D8 × historical/independent 的四个完整64次面板，均曾观察到七档领先各自同草稿标签的九个投机参考。这是已经保存的正面原型结果。它不自动证明跨草稿最强、原生实现最强或新全局剪枝有效；后续 H800 跨深度对比也暴露出有些差距接近测量波动及外部并发等限制。

后续研究做了三件事：

1. 拆开组合优势，确认来自上下文、执行还是跨请求分配。
2. 尝试少算候选、保护已有进度、减少读出和主机开销，扩大优势。
3. 用无树单链取代 LoopFill 候选生成，检查能否保留性能并形成更独立的机制。

当前结论：组合原型的性能有价值；纯全局路径置信度分配和后续剪枝没有建立独立净收益。无树共享 coda 链在完整 B64 六组基本保住性能，但新颖性和全档竞争力仍未完成验证。

## 2. 计数口径

- 正式每面板总共64次 batch 推理，跨 B=1/2/4/8/16/32/64 分配；不是每档64次。
- independent 配额为10/10/10/10/9/9/6；historical 为10/9/9/9/9/9/9。
- 每组每方法计时一次，每请求128输出；warmup 是排除的4个生成 token。
- “一组多臂”表示同一输入分别运行多个方法，不等于增加了独立采样组。
- 开发 slot0、CPU oracle、记录轨迹和 kernel 资格检查，不记作完整64次成绩。
- 吞吐按总输出 token / 总 inclusive 时间重算；不同 GPU、配置、arena 或运行时的绝对速度不能直接相减归因。

原冻结计划 SHA256：
`1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc`。

## 3. 围绕已建立优势的 Huginn 实验

| 实验与思路 | 实际覆盖 | 实测结论与取舍 | 证据 |
|---|---|---|---|
| 上下文 × 主机执行 × 分配范围的归因 | B1/B8/B64 × 两种负载，六组54臂；全部匹配共同 AR | metadata/plain 的24对工作计数相同，单遍观测改善5.07%–42.52%。固定 shared/metadata 时，独立 B64 的 global 为393.068、local 为401.160 token/s，global 低2.02%。纯跨请求分配未通过净收益门槛 | [归因结论](../experiments/20261205-huginn-attribution-controls/findings.md) |
| 部分循环状态与依赖机会诊断 | B8/B64，各 separate/shared，四条真实轨迹；没有新增速度点 | B64 约95%的步有请求进度差异，但多行祖先闭包仅约0.17%–0.26%；简单剩余工作加权未改善事后提交行指标。进度异质性存在，不等于已有收益 | [轨迹诊断](../experiments/20261205-huginn-state-opportunity/findings.md) |
| 驻留预算与执行预算分离；允许暂停/恢复 | 独立 B64 slot0，九臂，全部匹配 AR | shared 下每请求 cap3、全局 cap3、score/remaining 比 full 分别慢9.38%/12.19%/11.91%。行少5.10%–6.17%，core 调用多15.61%–21.39%。停止直接扩展硬上限 | [预算结果](../experiments/20261205-huginn-stage-budget/findings.md) |
| 保护最高分连续路径，软预算允许超额 | 独立 B64 slot0，四臂，全部匹配 AR | full392.439、local389.707、global386.658 token/s；相对 full 仍慢0.70%/1.47%。比硬 cap 减少串行损失，但未胜出 | [路径保护](../experiments/20261205-huginn-path-budget/findings.md) |
| 优化选择器实现，避免重复扫描 | 独立 B64 slot0，五臂，全部匹配 AR | local direct401.257，相对 full394.253 单点快1.78%；选择耗时0.742→0.124秒。global direct390.370，仍低于 full。局部实现改善没有建立全局分配优势 | [选择器](../experiments/20261205-huginn-direct-selector/findings.md) |
| 检查上述局部正结果能否覆盖其他负载 | B16/B32 各 slot0，共十臂 | local direct/full 为0.9729/0.9906，两档均未获益，global 也未胜过 full | [负载边界](../experiments/20261205-huginn-direct-load/findings.md) |
| 将策略冻结为仅活跃请求数达到64时剪枝 | 完整 independent64，七档768臂；64组全部匹配 AR | B64 full365.712、新策略358.006 token/s，低2.11%；六组五组更慢。B32 未触发剪枝，工作相同，约0.08%差距不归因于算法。原型领先参考不代表新增剪枝有效 | [完整覆盖审计](../experiments/20261205-huginn-protected64-independent/partial-audit.json)、[曲线](../experiments/20261205-huginn-protected64-independent/report.html) |
| 单独隔离 shared-coda | B1–B32 已完成58/64组，每组三臂；B64 六组没有速度结果 | shared/separate 的六档比值为1.0017/1.0247/1.0207/1.0241/1.0212/1.0181。B64 在模型加载时 KV 容量预检拒绝，不是 CUDA OOM。同前缀 target 诊断有未分类张量数值差异，不能宣称所有状态等价 | [单因素机器结果](../experiments/20261205-huginn-coda-only-fixed64/comparison.json)、[图](../experiments/20261205-huginn-coda-only-fixed64/report.html) |
| ordinary DECODE 确定性/普通算子模式 | H800 B1/B64 各两模式，共四组24臂 | B64 full 普通模式观测快2.29%，AR 仅快0.09%；但普通模式有输出差异且工作量也变。固定输入 core 见证证实该状态有宽度相关数值差异，不能推定所有漂移原因。没有扩成正式64 | [算子模式](../experiments/20261206-huginn-operator-modes/README.md) |
| pinned CPU metadata 与同 stream 异步上传 | H800 B64 slot0，两模式各 AR/WaveFront/full，共六臂 | 输出和工作严格相同。full 单点+3.78%，AR+1.56%，WaveFront−0.57%；属于公共底座机会，不能独占归为候选算法贡献 | [上传审计](../experiments/20261206-huginn-pinned-metadata/audit.json) |
| 无树 recurrent segment/rolling CUDA Graph | A800 B1/B8/B64 及 H800 B1；八个配置组，六组完整、两组保留 CUDA OOM | A800 B1 rolling16 +4.33%，H800 B1 +7.15%；A800 B8 的数个变体明显退化，B64 rolling16 −15.76%。B64 两个大图缓存配置发生真实 CUDA OOM；其中 affine 组已有部分计时，但组不完整。未推广全64 | [逐配置结果](../experiments/20261206-huginn-core-segment-graphs/screen-summary.json) |
| 共享物理 KV 公共前缀的 attention 加载 | H800 B64 slot0，AR/WaveFront/full 三臂；另有失效接线版本 | v1 新 kernel 调用为0，只是接线控制；v2 确认 dispatch 后，full 相对已归档 pinned 控制−7.82%，WaveFront−0.18%，输出和工作相同。停止当前 scalar 实现扩展。这与改变 draft 上下文的 shared-coda 是两个实验 | [真实 dispatch 结果](../experiments/20261206-huginn-shared-prefix/README.md) |
| Tensor Core 公共前缀 attention | 只做 baseline 硬件/工具资格检查 | NCU 未采到 kernel，生成门槛未通过；没有生成候选，也没有模型速度结果。不能列为成功尝试 | [工具失败](../experiments/20261206-huginn-prefix-tensorcore/README.md) |
| 无树稀疏反馈链与硬进度保护 | A800 原 B64 slot0，纳入12臂开发筛选 | 普通原型414.797、独立 coda 稀疏链395.325、硬保护400.893 token/s；无树路线初版尚有差距 | [12臂筛选](../experiments/20261206-huginn-sparse-credit-a800/report.html) |
| 未校准的局部置信度信用策略 | 同一 B64 开发筛选 | 389.219 token/s，未胜过硬保护或原型；不扩大阈值搜索 | [原始审计](../experiments/20261206-huginn-sparse-credit-a800/audit.json) |
| 选择性词表投影，省掉不需要决策的行 | 同一 B64；原型和保护链均给相同机会 | 保护链词表行34,990→27,711，速度400.893→400.035；原型414.797→405.878。减少 head 行数没有转为净收益 | [读出控制](../experiments/20261206-huginn-sparse-credit-a800/README.md) |
| 更早 D4 出生，D16/D24 纠错，保持链宽五个 entry | 同一 B64，一个候选臂 | 310.637 token/s；loop rows307,388，core1,584，相对旧 D8 保护链279,920/1,528均增加，替换/回滚也增加。停止此配置扩展 | [提前出生](../experiments/20261206-huginn-sparse-credit-a800/README.md) |
| 无树链单独加入 shared-coda | 同一 B64，shared 与 shared+保护两个臂 | shared415.841、shared+保护404.031 token/s。shared 链相对独立 coda 稀疏链约+5.19%，接近原型；保护没有继续改善 | [因素归因](../experiments/20261206-huginn-sparse-credit-a800/README.md) |
| 无树共享 coda 链的完整 B64 配额跟进 | 原 B64 六组，两方法共12臂，其中 slot0 携入既存包，其余五组逐组同进程配对；全部匹配 AR | 总吞吐原型376.993、无树链382.028 token/s，观测+1.34%，四组更快两组更慢。无树链不使用候选树/suffix/Top-N，但沿用 LoopCache 动态链 primitive 和已知 shared-coda，尚不足单独证明新颖性。B32 在截止预检停止，B16 未执行 | [完整 B64 报告](../experiments/20261206-huginn-chain-high-a800/report.html) |

上述各方向使用的物理卡和执行设置不同，表中只在原实验定义的控制内计算差值。完整 B64 跟进的 slot0 两臂来自不同进程/时间/源码提交，已在原报告披露，不把整个六组描述成一次同进程实验。

## 4. 形成优势过程中测试过的参数与机制

这些实验有些早于四个正面64次面板，不应全部叙述成“胜出以后新增的突破”。

| 思路 | 实际证据与结论 | 入口 |
|---|---|---|
| 将逐请求 Top-N 改为跨请求置信度预算 | 早期 Ouro B1/B64 的17臂真实有配额转移，但没有一致速度收益；不是未实现，也不是成功提速 | [confidence pruning](../experiments/20261203-confidence-pruning/README.md) |
| 在生成前决定 Top1/分叉/等待更深反馈 | 三模型32臂；Huginn B64 单分支等方案减少工作，但首轮仍未超过同轮 AR/强对照；后续增加 R8 成熟读出 | [generation gates](../experiments/20261203-generation-gates/README.md) |
| 只在 draft 触发且置信度达标时查 suffix | B64、Ouro/Huginn 共17臂；可降低无条件检索开销，Huginn 无 suffix 的单链仍有竞争力，更多检索不总有利 | [suffix gates](../experiments/20261203-suffix-gates/README.md) |
| R8/R16 深层反馈、窄树跨七档 | Huginn 七档42个开发测速臂；B8/B16 有优势，B64 和 B1 各有强参考胜出，固定窄树不能覆盖全档 | [depth bands](../experiments/20261204-huginn-depth-bands/README.md) |
| B8 的宽度单因素 N8/N12/N16 | 原 B8 slot0 六臂；三候选151.393/168.398/145.775 token/s。N12 比 N16 快15.52%，但不是越窄越快。随后冻结按活跃数切换的 N16/N12/N3 策略 | [width factor](../experiments/20261204-huginn-width-factor/README.md) |
| quiet window、metadata 合并与读出门控 | 降低主机策略同步成本有正面结果；部分“少决策”没有减少实际 coda/head 行，需要物理行数确认。后续54臂归因再单独验证 | [quiet windows](../experiments/20261204-quiet-windows/README.md)、[rowcap selective](../experiments/20261204-rowcap-selective/README.md) |
| 全词表融合读出 kernel | microbench 约3.30×，实际 B1/B8/B64 为−1.50%/+0.48%/−3.32%；边界反例存在候选 ID/概率契约差异，不能通用替换 | [regressions](../experiments/20261204-readout-regressions/README.md)、[旧审查报告第5节](../agent_review_report_20261205.md) |
| target 命中反馈分桶和跨请求统计 | 两类非单调 toy oracle、B1/B4/B16，共30个 CPU 配置；共享反馈六场景均未减少 core。真实 GPU 速度臂为0 | [target feedback CPU](../experiments/20261204-target-feedback-cpu/README.md) |

Ouro 上还测试了 shadow 暂停恢复、保护已投入前缀、精确旧子 logit margin/hold、相对 gap、R12/Top2 深度宽度联动、原生 argmax gate 以及线性执行。它们留下局部正点和大量负结果，未解决全档强基线问题。Ouro 已按用户要求停止新的算法搜索；详细数值保留在[旧审查报告第4节](../agent_review_report_20261205.md)，不能把这些 Ouro 开发臂计成 Huginn 的验证。

## 5. 强参考、公平性与外部原生实现检查

H800 原固定批矩阵已执行并归档八面板：Huginn D2/D4/D8 的独立与历史六面板，Ouro-1.4B D1 两面板，总512批，其中448新增、64复用。AR/方法记录4,978成功、零漂移、零缺失；另有91个 CopyLoop 原生容量拒绝和51个 LoopSpec-dual KV 预检失败。这说明计划已执行到终态，不代表每个方法在每档都有成功速度。

来源：[主矩阵终态](../experiments/20261206-h800-fixed-main/execution-completion.json)、[跨深度图](../experiments/20261206-h800-fixed-main/available-depths.html)。后续不能只选较弱草稿标签作为“最强 baseline”；应把 AR 和完整成功的跨深度参考一并解释，保留外部并发、跨 GPU/时段和 PackLoop 近似成本等边界。

另做了外部 MFH 原生兼容变体的 B1 资格检查，三项兼容配置显式披露。完成原 B1 十组，128 token/组，吞吐49.465 token/s；同十组归档的 CopyLoop51.963、LoopFill44.843、forest_full56.605。MFH 十组中五组匹配、五组有未分类 token 差异，所以49.465只能作含差异的观测速度，不作为正确性通过的强参考或 SOTA 结论。该路径不是共享 batch 全64验证。

来源：[原生资格与完整 B1 配额](../experiments/20261206-huginn-mfh-native-h800/README.md)。

## 6. 目前保留与未完成的方向

- 保留原组合原型作为性能起点；它的优势不因新剪枝失败而消失。
- shared-coda 单列为上下文设计，metadata/pinned 单列为公共执行优化；都不混入跨请求剪枝创新。
- 已测跨请求 path-score、score/remaining、硬 cap 和保护路径，没有建立独立净收益；停止把减少行数本身作为成功指标。
- 无树共享 coda 链已完成原 B64 六组，支持“脱离 LoopFill 候选树仍基本保住高 batch 性能”的有限判断；其他档位和 H800 新路线没有因此自动完成。
- 验证反馈驱动的决策仍是下一假说。此前 CPU 反馈分桶的负结果、此次 GPU 信用代理负结果都必须作为其对照，不能改名后视为新成功。新方案未实现、未取得 GPU 结果。
- Raven 尚未开展模型迁移实验；HPDC 所需独立机制、相关工作定位、稳健收益及推广证据仍待建立。

归档：本轮 A800 22个成功计时包、两个失败信号包及终态记录，均已在到期前独立上传、GET/SHA回验，并从 main 读回核验。各实验原始包与结果不由本文重写。
