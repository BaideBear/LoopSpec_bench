# Recurrent Transformer 高并发投机 Serving：论文研究规划与实验优先级

**版本：2026-12-05**\
**研究阶段：** 从原型性能探索转向论文问题收敛、机制归因与跨模型验证\
**候选论文方向：** Batch-Level Speculative Work Scheduling for Recurrent
Transformers

------------------------------------------------------------------------

## 0. 执行摘要

### 当前建议

将论文主线收敛为：

> 在多个 Recurrent Transformer 请求共享有限 GPU
> 计算资源时，联合调度各请求投机树中的可执行工作，使 GPU
> 时间更多地转化为最终可提交的正确 Token。

这不是再提出一种新的 Draft Tree，也不是简单把 LoopFill 的 per-request
Top-N 改成 global
Top-N。真正需要研究的是：不同请求的投机工作具有不同的预测质量、Recurrent
Progress、KV 状态和执行成本，固定的每请求预算无法充分利用共享 GPU。

暂定方向名称：

**Batch-Level Speculative Work Scheduling for Recurrent Transformers**

内部系统仍可称为 Global Speculation
Forest，但论文贡献应落在调度机制，而不是 Forest 这个数据结构名称。

### 当前证据

  ---------------------------------------------------------------------------------------------------------
  事项                    当前结论                                       证据状态
  ----------------------- ---------------------------------------------- ----------------------------------
  Huginn 当前 Forest 候选 四个固定 64 次面板的 28 个 Batch               强正面观察，但单遍计时且尚未盲测
                          档位均领先同轮九个投机基线                     

  Huginn 高负载           d4 两个面板在 B32/B64 有明显优势；d8           有效，但需拆解归因
                          historical 优势很小                            

  Forest 独立算法贡献     尚未与 Shared-Coda、Quiet Metadata             未证明
                          等执行优化正交分离                             

  Ouro-1.4B               首轮七档均未胜出；后续宽树、Gap、R12、Margin   明确负结果
                          对照也未胜出                                   

  Ouro-2.6B               B16 Forest 落后 PackLoop；B64 在计时前因 KV    负结果 / 无速度数据
                          容量预检失败                                   

  跨模型泛化              尚未证明                                       待 Raven 验证

  真正在线动态 Serving    固定 Batch 证据不足                            待验证

  论文 Novelty            需要与 LoopFill、PackLoop、MFH 严格区分        尚未锁定
  ---------------------------------------------------------------------------------------------------------

### 研究决策

1.  **主力模型收敛到 Huginn + Raven。** Raven-Llama-3.2
    作为第一迁移模型，Raven-OLMo-2 作为第二模型；TinyLlama
    作为补充。Ouro 暂时退出主力开发，保留为负结果和架构边界对照。
2.  **不再把更大的 Tree、更复杂的 Margin、更动态的 R12/Top-K
    作为默认探索方向。**
    已有多轮负结果，除非新证据明确指出瓶颈，否则不继续扩展。
3.  **先证明全局调度的独立收益，再做新算法。** 必须比较 per-request
    budget、equal global budget、active-count budget、global score
    budget 和 cost-aware utility scheduling。
4.  **把真实共享 Serving Runtime 作为论文核心实验。** 多个独立进程通过
    MPS 并发，不等价于一个共享 ModelRunner/Batch Scheduler
    对多个请求做联合调度。
5.  **把 Meet the Future
    Halfway（arXiv:2611.40037）列为第一梯队竞争工作。** 它已经包含 Tree
    Admission、yield-based
    gating、硬件感知预算和并发实验，必须先复现和逐项比较。

------------------------------------------------------------------------

## 1. 研究问题与 Recurrent 特有的系统矛盾

对一个具有 (T) 次 Recurrent Iteration 的模型，生成一个最终 Token
通常需要完成完整的 Recurrent 计算。投机解码让多个 Token Position
在不同循环深度并行推进，以提高共享权重执行的有效产出。

但 Loop 自投机与普通 AR Spec 有重要区别：

-   普通 AR Spec 通常由 Draft Model 提出候选，再由 Target Model
    对候选块并行验证。
-   Loop 自投机中的候选位置本身也要经过多次 Recurrent Core 执行；完整
    Target Verification 的成本高，候选位置的计算进度会占用共享 Recurrent
    Batch。
-   祖先 Token 被拒绝后，其后代依赖的计算状态可能全部失效。
-   为降低路径失效风险而扩大 Tree，又会增加候选节点、KV 状态和 GPU
    执行工作。

因此，核心矛盾不是"候选越多越好"，而是：

\[ `\text{Speculative Work}`{=tex} `\longleftrightarrow`{=tex}
`\text{Committed Correct Tokens}`{=tex} \]

需要最大化单位 GPU 时间内最终能够提交的正确 Token，而不是 Draft 数、Tree
节点数、Acceptance Rate 或单纯的 Loop Pass 数。

### 研究问题

-   **RQ1：** 固定 per-request Tree Budget
    在异质请求和动态负载下是否造成资源分配浪费？
-   **RQ2：** 全局分配预算能否在相同总计算资源下，比 per-request Top-N
    或等额预算产生更多可提交 Token？
-   **RQ3：** 调度时考虑候选生存概率、Recurrent Progress、KV 状态和实测
    Batch 边际成本，是否比只按节点数或置信度排序更有效？
-   **RQ4：** 这种调度收益能否在 Huginn、Raven-Llama 和 Raven-OLMo
    上成立，并转化为在线 Serving 的 Goodput / Latency 改善？

------------------------------------------------------------------------

## 2. 当前进度与证据边界

本节以 `agent_review_report_20261205.md`（2026-12-05
14:42）为当前实验状态基准。

### 2.1 当前 Forest 实现

共享执行底座复用 LoopSpec 兼容的 SGLang ModelRunner 和
`Runtime.BatchPolicy` 路径，在 `bench/recurrent/` 中管理循环状态、候选和
KV。

当前 Forest 主要包含：

-   每个 Request 独立的逻辑投机树；
-   每个请求精确 Root 的推进保障；
-   同一执行 Batch 内跨请求的候选预算分配；
-   祖先依赖、Loop Depth 和 KV 可见性约束；
-   暂停、恢复、淘汰及已有计算进度保留；
-   完整 Target 决定最终提交 Token。

当前最好配置：

`load_single16_middle12_copy8_quiet_metadata`

  活跃请求数 A     候选上限 N   Suffix 预算 Q 行为
  -------------- ------------ --------------- -----------------------------------
  A ≤ 4                    16               4 single 分支，固定 R8/R16/R24
  5 ≤ A ≤ 8                12               4 缩小候选预算
  A \> 8                    3               0 关闭 Suffix 查询，保留完整 Target

**边界：** 这是按活跃请求数分档的统一候选，不是完整的逐请求动态
Depth--Breadth Forest。当前 Huginn 仍固定 R8/R16/R24，没有在线选择 R4。

### 2.2 Huginn 正面结果

四个固定 64 次面板：

-   d8 historical
-   d8 independent
-   d4 historical
-   d4 independent

每个面板覆盖 B=1/2/4/8/16/32/64。四个面板共 28 个配置，均观察到 Forest
领先同轮九个投机基线。

相对同轮最强九个投机基线：

  --------------------------------------------------------------------------
           Batch  d8 historical d8 independent  d4 historical d4 independent
  -------------- -------------- -------------- -------------- --------------
               1        +16.25%         +9.58%        +21.39%        +20.49%

               2        +13.97%        +20.20%        +21.98%        +23.42%

               4        +13.59%        +19.74%        +26.44%        +23.79%

               8        +12.00%        +14.96%        +44.61%        +25.66%

              16         +0.45%         +4.60%        +31.01%        +36.81%

              32         +4.86%        +10.59%        +65.64%        +66.51%

              64         +2.12%         +5.51%        +77.26%        +64.98%
  --------------------------------------------------------------------------

重要解释：

-   d8 historical 的 B16/B64 优势很小，不能宣称稳定领先。
-   d4 historical B64 相对九个基线为 1.7726×，但相对包含 AR 的最强参考为
    1.7292×。
-   d4 independent B64 相对九个基线为 1.6498×，但相对包含 AR
    的最强参考为 1.4644×。
-   d4/d8 是对手 Draft 标签；Forest 四个面板自身都采用 R8/R16/R24。
-   每组每方法只计时一次；完整 64 组不等于有重复统计或未见输入盲测。

当前正面结果同时包含 Forest Policy、Shared-Coda Cache、Quiet Metadata 和
N/Q 负载规则，尚不能全部归因于全局候选分配。

### 2.3 Ouro 负结果

Ouro-1.4B
首轮完整面板七档均未超过同轮最强九个投机基线。之后的尝试也没有改变结论：

-   N16/Q4 宽树明显退化；
-   Linear Split 略有局部收益，但仍低于 PackLoop；
-   Relative Gap Top-2 在 B1/B16/B64 均退化；
-   R12 Single、R12 Top-2 和在线深度/宽度联动均未晋级；
-   精确 Sub-Margin 减少少量行数，但未转化为端到端收益。

Ouro-2.6B 的 B16 Forest 为 270.613 tokens/s，PackLoop 为 326.310
tokens/s；B64 在计时前因 KV Pool 容量预检失败，没有速度点，不能记录为
OOM 或 0×。

**决策：** Ouro
不再作为主线调优对象。保留已有负结果；除非后续论文问题必须研究
Full-stack Recurrent 架构，否则不继续投入大量调度算法开发。

### 2.4 证据能支持什么、不能支持什么

可以支持：

-   当前 Forest 原型在 Huginn 的特定固定 Batch 实验中有正面观察；
-   按活跃请求数收缩投机预算是有用的控制策略；
-   高负载下，更多候选工作并不必然带来更高吞吐；
-   实际 GPU 工作量、Batch 形状和执行路径会影响端到端结果。

不能支持：

-   全局置信度分配已被证明优于 per-request Tree Budget；
-   当前 Forest 已经跨 Recurrent 模型泛化；
-   Depth--Breadth 联动已经有效；
-   固定 Batch 已经证明真实在线 Serving 优势；
-   所有性能提升均来自 Forest 算法，而非 Shared-Coda / Quiet Metadata
    等执行优化。

------------------------------------------------------------------------

## 3. 模型范围：Huginn + Raven

  ------------------------------------------------------------------------------------------
  模型                 角色                     Recurrent 结构             优先级
  -------------------- ------------------------ -------------------------- -----------------
  Huginn-0125          已有正面结果的主力模型   32-step P/R/C              P0

  Raven-Llama-3.2      第一跨模型验证           32-step                    P0
                                                P/R/C，Prelude/Core/Coda = 
                                                4/6/4                      

  Raven-OLMo-2-0425    KV / Attention 差异验证  32-step                    P1
                                                P/R/C，Prelude/Core/Coda = 
                                                4/6/4                      

  Raven-TinyLlama-3T   小模型和高并发补充       32-step                    P2
                                                P/R/C，Prelude/Core/Coda = 
                                                4/8/4                      

  Ouro-1.4B / 2.6B     负结果与架构边界对照     Full-stack recurrence，4   非主线
                                                次循环                     
  ------------------------------------------------------------------------------------------

Raven-Llama 是第一迁移模型：已有多个 Loop Spec 工作使用，且 MFH
也有对应结果。

Raven-OLMo 用于验证 KV / Attention 成本差异下的适应能力。TinyLlama
放在补充阶段，避免第一阶段同时增加过多模型适配工作。

论文应明确限定为 32-step P/R/C Recurrent
Transformers，而不是声称适用于所有 Recurrent Transformer。

------------------------------------------------------------------------

## 4. Related Work 与 Novelty 风险

### 4.1 LoopFill：Per-request Tree Construction 与 Node Budget

LoopFill（[arXiv:2611.19649](https://arxiv.org/abs/2611.19649)）已经包含：

-   Local / Global Suffix Retrieval；
-   Shallow Loop Top-K；
-   多来源候选进入同一棵 Request-local Tree；
-   相同 Prefix 节点合并；
-   Path Score；
-   每个 Request 的 Top-N 节点保留；
-   不同 Request、不同 Loop Depth 的节点进入共享 Block 执行；
-   Full-depth Root Verification 和 Root Promotion。

LoopFill 已经指出，Node Budget 会影响 Batch
吞吐。因此不能把以下内容单独作为 Novelty：

-   使用 Forest 作为数据结构；
-   多请求候选进入同一个 GPU Batch；
-   根据 Batch Size 调整每请求 N；
-   Path Score + Top-N；
-   Root Promotion 复用计算。

**可争取的差异：** LoopFill 的 Tree
构造和剪枝主要是每请求独立完成，随后共享 Block
执行。我们的目标是让多个请求的投机工作在同一个共享 Runtime
中竞争全局执行预算，由统一调度器决定每个请求的哪些工作值得继续推进。

### 4.2 PackLoop：强执行基线

PackLoop（[arXiv:2611.30205](https://arxiv.org/abs/2611.30205)）已经研究：

-   Request × Loop Row；
-   同一 Row 内积累多个 Token Position；
-   Row Packing；
-   根据 Ready Cell 到达率、KV Row 读取成本和错误风险做 EOQ Admission；
-   在 Wavefront 与 Block Execution 之间调整。

不能只声称"我们考虑真实 GPU 成本"，因为 PackLoop 已经有硬件感知
Admission。

**可争取的差异：** 我们不是只决定某个 Request 的 Row
何时积累到阈值，而是联合选择多个 Request Tree
中的不同执行动作，并考虑它们在同一共享 Batch
中的边际时间和未来可提交价值。

PackLoop 必须进入 Raven/Huginn 的强基线列表。

### 4.3 Meet the Future Halfway：最重要的新竞争工作

论文：**Meet the Future Halfway: Foresight-Guided Speculative Decoding
for Looped
Transformers**，[arXiv:2611.40037](https://arxiv.org/abs/2611.40037)。

注意命名：该论文作者也将方法称为 LoopAhead。它与此前 arXiv:2610.21594
的训练式 LAD LoopAhead 不是同一篇工作。本文简称为 **MFH (2611.40037)**。

MFH 已经包含：

-   Early Bonus Logits；
-   Request-local Aho--Corasick Candidate Automaton；
-   历史 n-gram 和 branch-local (q_1) Top-K 候选；
-   Compact Draft Tree；
-   Tree Node Budget (N) 与 Path Depth (D)；
-   Shallow Tree Verification；
-   Block Wavefront；
-   多 Token 连续提交；
-   (q_2) 备用 Proposal；
-   Root / Descendant 状态复用；
-   Yield-based Tree Admission；
-   可选 measured-cost policies。

其默认 Tree 配置为 (N=8,D=6)，并根据模型调整候选 breadth /
reserve。Yield Gate 根据过去选出的 (q_1) 路径长度做 EMA，低 yield 的
Root 暂停 Tree Work，并周期性 probe。

因此，按候选质量或历史收益决定是否开展 Tree Work，已经不是新的研究点。

MFH 的并发实验：

-   4 / 8 Clients；
-   A800；
-   AR 使用原生 Continuous Batching；
-   MFH 使用 NVIDIA MPS 下的多个独立模型副本；
-   Raven-Llama 在 4 / 8 Clients 下报告 4.11× / 2.30×；
-   OLMo-2 报告 3.24× / 1.82×；
-   Huginn 报告 1.77× / 1.15×。

其主要实验是单 GPU 上逐请求运行；并发实验通过独立 Replicas +
MPS，而不是在一个共享 Recurrent ModelRunner 中将所有 Request Tree
放进同一个全局 Work Queue。

**潜在研究空间：** 真正的共享模型实例、共享 Recurrent Batch、跨请求 Tree
Work Allocation、在线 Admission 与全局执行成本管理。

但这只是基于论文公开执行架构识别出的空间。必须进一步审查其代码，确认是否存在未在论文中充分描述的共享调度能力。

MFH 还报告了 Block Advancement 的显著贡献。因此我们不能把多 Token Block
推进本身作为论文创新。

### 4.4 其他基线

  ---------------------------------------------------------------------------
  工作                                需要比较的原因
  ----------------------------------- ---------------------------------------
  WaveFront                           单路径 Recurrent Pipeline

  LoopSpec                            浅层 Proposal、可选第二 Proposal

  CopyLoop                            Context Suffix Chain

  LoopCache                           Dynamic Draft / Cyclic KV

  LoopSkim                            Multi-depth Verification

  DAS-Wave                            Mature Prefix KV / Parallel Refinement

  LoopFill                            Multi-source Tree + Top-N

  PackLoop                            Row Packing + EOQ

  MFH (2611.40037)                    Early Logit Tree + Block Wavefront +
                                      Yield Admission

  LoopAhead (2610.21594)              Learned
                                      LAD；如不训练，仅在可获得权重时做补充
  ---------------------------------------------------------------------------

**P0 强基线：** AR、LoopSpec、WaveFront、LoopFill、PackLoop、MFH、当前
Forest。\
**P1 补充：** CopyLoop、LoopCache、LoopSkim、DAS-Wave。\
**P2：** 训练式旧版 LoopAhead。

------------------------------------------------------------------------

## 5. 论文核心定位与拟议贡献

### 不应采用的定位

不建议把以下内容单独作为论文贡献：

-   我们提出 Global Speculation Forest；
-   我们提出更好的 Draft Tree；
-   我们用全局 Top-N 替代每请求 Top-N；
-   我们根据 Margin 动态调整 Top-K；
-   我们增加 Shadow Branch。

这些要么与已有工作高度重叠，要么目前缺乏实验支持。

### 推荐定位

**Batch-Level Speculative Work Scheduling for Recurrent Transformers**

核心论点：

> Existing recurrent speculative decoders organize and prune speculative
> candidates primarily within each request, then batch the selected work
> for execution. Under a shared online serving instance, requests have
> heterogeneous candidate quality, recurrent progress, KV cost, and
> future work. A fixed per-request budget can therefore allocate GPU
> resources poorly. We introduce a batch-level scheduler that selects
> speculative execution actions across request-local trees using their
> expected marginal commitment value and measured marginal batch cost.

候选贡献：

1.  **问题与实证分析：** 证明 per-request
    固定预算在异质动态负载下会导致资源分配不均。
2.  **全局投机工作调度器：** 在依赖和 KV 约束下，联合选择不同 Request
    Tree 的执行动作。
3.  **共享 Recurrent Runtime 实现与评估：** 在 Huginn 和 Raven
    上评估吞吐、Goodput、尾延迟和计算浪费。

以上均为候选贡献，必须通过实验验证。

------------------------------------------------------------------------

## 6. 算法设计：从 Node Ranking 转向 Execution-Action Scheduling

### 6.1 Forest 作为状态容器

每个 Request 保留自己的 Tree：

\[ `\mathcal `{=tex}T_i=(V_i,E_i),`\qquad`{=tex}
`\mathcal `{=tex}F=`\bigcup`{=tex}\_{i=1}\^{M}`\mathcal `{=tex}T_i \]

调度器不直接简单地对所有 Node 排序，而是枚举可执行动作。

### 6.2 第一版动作集合

  Action    含义
  --------- ------------------------------------------
  Advance   将已有可执行节点推进一个 Recurrent Stage
  Readout   对已到达指定深度的节点执行必要 Readout
  Expand    使用已有候选源扩展节点
  Suspend   暂停低收益节点并保留必要状态
  Resume    恢复此前暂停且仍满足状态契约的节点
  Commit    对已完成 Full-depth 的 Root 按序提交

第一版不要求同时支持任意宽度分叉、任意深度变化和所有 Draft
Source。先使用稳定的候选生成逻辑，研究跨请求调度。

### 6.3 可执行性约束

Action 必须满足：

1.  所有祖先依赖已经满足；
2.  Token Position 和绝对位置正确；
3.  Recurrent Depth 与目标 Stage 匹配；
4.  KV Role、Ownership、Read Bound 和 Prefix Context 一致；
5.  State Slot 有效且未被释放；
6.  不违反每请求 Root 的必要推进约束；
7.  不超过显存和物理 Batch 容量。

不能因为两个 Request 的 Token 相同就共享 KV 或 Hidden
State。跨请求可以共享候选统计或调度预算，但计算状态必须满足完整身份和所有权约束。

### 6.4 价值估计

候选 Node 的 Path Score 不能直接作为跨请求执行价值。

\[ V(a)=
`\mathbb `{=tex}E\[`\text{新增可提交 Token}`{=tex}`\mid `{=tex}a\] \]

\[ C(a`\mid `{=tex}B)=
T\_{`\mathrm{batch}`{=tex}}(B`\cup `{=tex}a)-T\_{`\mathrm{batch}`{=tex}}(B)
\]

其中 (B) 是当前准备执行的物理 Batch。

调度优先级：

\[ Priority(a`\mid `{=tex}B)=`\frac{V(a)}{C(a\mid B)}`{=tex} \]

注意：

-   (V(a)) 不是简单的单节点概率；
-   子节点生存概率应条件于所有祖先路径；
-   已执行的计算属于沉没成本，不能重复计为未来收益；
-   不同动作可能有依赖，不能总是独立相加；
-   实际 GPU Batch Cost 是非线性的，不能简单把每个 Node 的独立时间相加。

### 6.5 不使用可学习预测器

第一版不训练新模型，也不拟合复杂策略网络。

建议：

-   用独立 Calibration Workload 构建 Recurrent Execution Cost Database；
-   按 Batch Size、KV Length、Loop Stage、WorkItem 数量、Row Layout
    和模型类型查询时间；
-   对候选生存率使用简单的分模型、分深度统计校准；
-   使用简单 Greedy / Budgeted Scheduling；
-   保留 Root Progress 和请求公平性约束。

### 6.6 全局调度流程

``` text
At each scheduling epoch:

1. Collect all active Request-local Trees.
2. Protect required Root / commit progress.
3. Enumerate dependency-ready execution actions.
4. Reject actions with invalid KV/state ownership or ancestry.
5. Estimate each action's expected incremental commitment value.
6. Query the execution-cost database for marginal batch cost.
7. Select a feasible action set under GPU / memory / fairness budgets.
8. Build compatible physical batches.
9. Execute Recurrent stages and Readouts.
10. Commit exact Full-depth outputs.
11. Retain compatible states; suspend or evict invalid descendants.
12. Update per-request statistics and workload state.
```

第一版调度器不要加入复杂预测模型、强化学习或大规模 Shadow Branch。

------------------------------------------------------------------------

## 7. 关键假设与可证伪条件

  -------------------------------------------------------------------------------------------------
  假设                             预期                                     如何证伪
  -------------------------------- ---------------------------------------- -----------------------
  H1：异质请求下 per-request       请求候选价值和执行成本差异导致资源浪费   Global Equal Budget 与
  固定预算不是最优                                                          Per-request Budget
                                                                            没有差异

  H2：跨请求联合分配优于简单分档   相同总预算下产生更多提交 Token           Request-aware 不优于
                                                                            Active-count

  H3：实测 Batch 边际成本优于 Node 物理执行形状影响动作成本                 Cost-aware 与
  Count / FLOPs                                                             Node-count
                                                                            调度无稳定差异

  H4：动态到达会放大全局调度收益   请求进出时需要重新分配预算               固定 Batch 有收益，在线
                                                                            Arrival 无收益

  H5：Recurrent Progress 与 KV     同样置信度的节点因进度和 KV              加入进度/KV
  状态是关键价值因素               成本不同而有不同价值                     特征不能改善调度

  H6：机制具有模型迁移性           Huginn 与 Raven 都有收益                 只在 Huginn 有效，Raven
                                                                            持续无效
  -------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 8. 实验优先级

### P0：Related Work 与竞争基线审查

**优先级最高，先于新算法开发。**

任务：

1.  完整阅读 MFH (2611.40037)；
2.  检查官方代码，确认 Tree Admission、Yield Gate、Cost Policy、MPS
    并发和 Batch 执行；
3.  明确并发是独立 Replicas 还是共享 Scheduler；
4.  对照 LoopFill、PackLoop，列出已有机制与我们真正不同的机制；
5.  更新 Related Work / Novelty Matrix。

验收：有逐项机制对照、代码入口和实验配置证据，不把已有 Yield
Admission、Tree Budget 或 Block Wavefront 重新包装为创新。

**停止条件：** 如果 MFH
的实际代码已经实现我们准备提出的同一共享多请求调度机制，必须重新选题，而不是仅更换术语。

### P1：Raven-Llama 最小迁移

先判断 Huginn 正面结果能否迁移。

第一轮只跑：

-   SGLang AR；
-   LoopSpec；
-   WaveFront；
-   PackLoop；
-   MFH；
-   当前 Forest。

Batch：B=1/4/8/16/32/64。

保持同一 GPU、模型、Dtype、Attention Backend、输入、输出长度、KV / State
容量规则、公共执行优化和计时边界。

验收：输出正确、Forest 稳定运行、完整吞吐曲线、记录 Core Rows、Coda
Rows、KV 和 Host Overhead。

P1 不要求立即胜出，而是确认迁移成本和基本性能。

### P2：公平归因实验

这是最重要的机制实验。

固定同一个候选生成器和执行底座：

  实验   预算分配方式                目的
  ------ --------------------------- -------------------------------------
  A      Per-request Top-N           LoopFill 式预算基线
  B      Global Equal Budget         共享总预算但不考虑请求差异
  C      Active-count Budget         当前成功规则
  D      Global Path-score Budget    所有请求候选统一按路径分数竞争
  E      Global Utility Scheduling   使用增量可提交价值和边际 Batch Cost

所有策略必须使用相同 Draft Sources、Tree
Construction、Target、总候选/计算预算、State/KV 管理和物理 Batch
Executor。

同时做两类 Workload：

-   **Homogeneous：** 请求长度、候选质量和后缀命中接近；
-   **Heterogeneous：** Prompt 长度、KV Length、候选质量、Suffix 命中和
    Recurrent Progress 不同。

关键结果：Global Utility
在异质负载下有独立收益，并且不是因为多用了计算。

### P3：执行成本数据库与调度动作选择

在 P2 有正面证据后进行。

Profile 维度：

-   Batch Size；
-   KV Length；
-   Recurrent Stage；
-   WorkItem 数量；
-   Row / Block Layout；
-   是否需要 Readout；
-   是否包含 Coda；
-   模型类型。

采用独立 Calibration Workload，使用实测时间表查询，不先做复杂拟合函数。

比较：

1.  Node Count Budget；
2.  FLOPs / Loop Rows Budget；
3.  Profiled Marginal Time Budget。

如果第三种没有稳定优势，不继续复杂化成本模型。

### P4：真正 Online Serving

使用统一 SGLang Runtime，支持动态 Request Admission 和 Continuous
Batching。

  场景                   目标
  ---------------------- ------------------------
  稳态 Poisson Arrival   不同负载下 Goodput
  Bursty Arrival         突发请求时的资源收缩
  负载升高再下降         动态预算调整
  请求长度异质           不同 KV Cost 下的分配
  输出长度异质           长短请求共存时的公平性

报告 Offered Load、Throughput、Goodput、P50/P95/P99 TTFT、TPOT、E2E
Latency、Queue Waiting Time、GPU Utilization、每请求 Recurrent
Work、Wasted Work 和 Request Fairness。

真实在线 Serving 是系统论文成立的必要证据，不能用静态 Batch 替代。

### P5：跨模型验证

顺序：

1.  Huginn；
2.  Raven-Llama；
3.  Raven-OLMo；
4.  TinyLlama（补充）。

至少 Huginn 和 Raven-Llama 必须证明核心机制有效；Raven-OLMo 验证 KV /
Attention 差异下的泛化。

如果只在 Huginn 成立，不能声称对 P/R/C Recurrent Transformer 普遍成立。

### P6：可选算法扩展

只有 P2--P5 发现明确瓶颈后才考虑：

  ----------------------------------------------------------------------------------------
  方向                    启动条件                                 当前优先级
  ----------------------- ---------------------------------------- -----------------------
  Depth--Breadth 联动     已证明候选深度与宽度是主要成本来源       低

  Rollback-aware Shadow   Profile 证明早期错误造成大量可避免工作   低
  Branch                                                           

  Native Gate / Selective Readout / Coda 是主要瓶颈                低
  Readout                                                          

  更复杂 Margin           已有 Margin 对照明确失败，除非出现新证据 暂停

  Learned Scheduler       当前不训练新模型，简单规则尚未充分验证   不做
  ----------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 9. Benchmark、公平性与指标

### 9.1 主 Baseline

至少包含：

1.  SGLang AR；
2.  LoopSpec；
3.  WaveFront；
4.  LoopFill；
5.  PackLoop；
6.  MFH (2611.40037)；
7.  Current Forest；
8.  Global Utility Scheduler。

补充实验加入 LoopCache、CopyLoop、LoopSkim 和 DAS-Wave。

### 9.2 公共优化公平性

Shared-Coda、Quiet Metadata、CUDA Graph、Attention Kernel、KV Layout
等如果属于公共执行优化，应尽可能向所有适用方法开放。

需要区分：

-   Algorithm Gain；
-   Runtime / Kernel Gain；
-   Joint System Gain。

否则无法说明论文贡献来自调度算法还是某个特定模型的执行优化。

### 9.3 计时协议

当前固定 64 次实验每臂仅一次。论文最终实验应使用：

-   至少 3--5 次 paired runs；
-   交替或随机化运行顺序；
-   同一 GPU 上配对比较；
-   独立 Calibration Prompt；
-   未见过的 Held-out Evaluation Prompt；
-   相同 Arrival Trace；
-   保留所有失败和容量拒绝；
-   对核心结果报告置信区间。

不要将不同 GPU、不同配置、不同 Draft
标签的最好点拼接成一个虚构的最强基线。

### 9.4 计算与状态指标

必须区分：

-   Logical Loop Steps；
-   Physical Recurrent Rows；
-   Coda / Readout Rows；
-   执行后被丢弃的 Rows；
-   KV Read / Write Bytes；
-   Reused Completed States；
-   Wasted Recurrent Work。

推荐指标：

\[ `\text{Useful Work Ratio}`{=tex} =
`\frac{\text{最终可复用的 Recurrent Work}}`{=tex}
{`\text{全部已执行 Recurrent Work}`{=tex}} \]

\[ `\text{Committed Throughput}`{=tex} =
`\frac{\text{Committed Correct Tokens}}`{=tex} {`\text{GPU Time}`{=tex}}
\]

Useful Work Ratio 是解释指标，最终仍以端到端 Throughput / Goodput
和延迟为准。

### 9.5 正确性协议

第一阶段以 Greedy Exact Target Commit 为主：

-   Full-depth Target 决定提交 Token；
-   暂停或恢复不能改变完整 Prefix；
-   KV 必须满足 Context、Position、Stage、Role 和 Ownership 契约；
-   Sampling 需要独立处理 proposal distribution 和 rejection
    correction；
-   不能把随机数顺序变化造成的差异误判为算法收益；
-   所有算法使用相同数值精度和 Attention Backend。

若后续允许有限质量损失，必须作为独立实验模式，报告质量变化与速度收益，不能用它掩盖无损模式的失败。

------------------------------------------------------------------------

## 10. Go / No-Go 标准

### Go 条件

进入完整论文写作前，至少满足：

1.  Huginn 正面结果完成因果归因；
2.  Raven-Llama 上核心调度机制可以运行；
3.  同一执行底座下 Global Utility Scheduling 超过充分调优的 per-request
    Tree Budget；
4.  在异质 Workload 下有稳定收益；
5.  在线 Serving 下 Goodput 或尾延迟得到改善；
6.  不以增加大量额外计算换取表面接受率；
7.  与 MFH、LoopFill、PackLoop 的差异有代码和实验依据。

建议预先确定实际意义阈值，例如高负载下相对最强强基线至少有 5--10% 的稳定
Goodput / Throughput 改善，或在同等 Goodput 下显著降低 P95/P99
延迟。阈值应在正式实验前确定。

### No-Go 条件

出现以下任一情况，应暂停或调整主线：

-   Global Budget 不优于 Per-request Budget；
-   Global Utility 不优于简单 Active-count Rule；
-   收益完全来自 Shared-Coda / Quiet Metadata；
-   只在同质 Historical Workload 有收益；
-   Raven-Llama 上无法复现 Huginn 的机制优势；
-   在线 Serving 下收益消失；
-   成本模型复杂度远高于可测收益；
-   MFH 代码已经覆盖相同的共享多请求调度机制。

如果只有 Huginn 有效，考虑将论文范围改为特定 P/R/C
架构优化，但需要重新评估系统论文价值。

如果 Global Scheduling 无法成立，但 Shared-Coda / Metadata / KV
优化有稳定收益，则考虑转向 Recurrent Execution Runtime
Optimization，而不是继续包装 Forest。

------------------------------------------------------------------------

## 11. 论文结构建议

### 1. Introduction

Recurrent Transformer 的生成成本、Loop Speculative Decoding
的计算浪费、per-request Tree Budget 的局限、共享 GPU
下的请求异质性、核心 insight 和贡献。

### 2. Background and Motivation

Recurrent Transformer P/R/C、LoopSpec / WaveFront / LoopFill / PackLoop
/ MFH、Per-request Tree 与共享 Batch 执行过程、固定预算失败案例。

### 3. Problem Characterization

Request-level candidate quality、Recurrent Progress、KV / Context
Cost、Physical Batch Cost、Rollback / Wasted Work，以及为什么 Node Count
和 Path Score 不能代表实际执行价值。

### 4. Design

Request-local Tree、Global Work Queue、Action Enumeration、Feasibility /
State Ownership、Marginal Cost Database、Global Utility
Scheduling、Fairness / Root Progress、Commit / Rollback。

### 5. Implementation

SGLang Integration、Loop Model Adapter、State Bank、KV Manager、Batch
Builder、Online Admission、Profiler。

### 6. Evaluation

Huginn + Raven、Baselines、Fixed Batch、Homogeneous /
Heterogeneous、Online Dynamic Arrival、Goodput / Tail
Latency、Ablations、Cost and Memory Analysis。

### 7. Discussion and Limitations

模型架构范围、Sampling、数值精度、模型规模和多 GPU 扩展、有损优化边界。

------------------------------------------------------------------------

## 12. 最终开发优先级

  ------------------------------------------------------------------------
  优先级                  工作                    为什么现在做
  ----------------------- ----------------------- ------------------------
  P0                      MFH (2611.40037)        先确认 Novelty 是否成立
                          代码与机制审查          

  P1                      Raven-Llama 移植当前    验证 Huginn
                          Forest                  正面结果能否迁移

  P2                      Huginn Forest 正交消融  拆解真正的算法贡献

  P3                      Per-request / Equal /   直接验证核心论文假设
                          Active-count / Global   
                          Utility 对照            

  P4                      Profile Database 和边际 为调度器提供真实成本
                          Batch Cost              

  P5                      Raven-OLMo 验证         检验 KV / Attention
                                                  差异下的泛化

  P6                      Online Dynamic Serving  建立系统论文的最终证据

  P7                      Shadow / Depth--Breadth 仅在 Profile
                          等扩展                  证明必要时启动
  ------------------------------------------------------------------------

### 立即执行的三个任务

**任务 1：** 审查 MFH (2611.40037)
官方代码，确认其并发模式、Admission、Cost Policy 和请求间资源管理边界。

**任务 2：** 在 Raven-Llama 上迁移当前 Huginn Forest，先跑
AR、LoopSpec、WaveFront、PackLoop、MFH 和 Forest 的小规模同机对照。

**任务 3：** 在 Huginn 上做 Shared-Coda、Quiet
Metadata、Active-count、Equal Budget 和 Global Budget 的最小正交消融。

这三个任务完成前，不启动新的复杂 Margin、R12、Top-K 或 Shadow 机制。

------------------------------------------------------------------------

## 13. 最终研究判断

当前最有价值的结果是 Huginn 上已经出现正面的高负载 Forest
系统表现；最大风险是这份收益尚未完成因果归因，而且最新 MFH 已经在 Tree
Admission、Yield-based Budget 和并发执行方面做了大量工作。

因此，论文不能以"我们也做了一棵跨请求 Forest"为核心。

**真正值得争取的论文贡献是：在一个共享 Recurrent Runtime 中，把多个
Request 的投机候选视为竞争 GPU
资源的执行工作，并根据可提交价值与真实边际执行成本进行联合调度。**

这条路线有三个研究门槛：

1.  必须超过充分调优的 per-request Tree Budget；
2.  必须超过已有硬件感知 Admission 和 Row Packing 基线；
3.  必须在真实动态 Serving 中体现收益。

如果这三个门槛都通过，我们就有机会形成一篇有明确系统贡献的 Recurrent
Transformer Serving
论文。否则，应及时收敛或更换主线，而不是不断增加调度规则来解释已有结果。

------------------------------------------------------------------------

## 参考工作

-   LoopSpec: https://arxiv.org/abs/2609.17184
-   WaveFront Decoding: https://arxiv.org/abs/2609.23033
-   CopyLoop: https://arxiv.org/abs/2610.38822
-   LoopAhead (learned LAD): https://arxiv.org/abs/2610.21594
-   LoopFill: https://arxiv.org/abs/2611.19649
-   LoopSkim: https://arxiv.org/abs/2611.19896
-   DAS: https://arxiv.org/abs/2609.34538
-   LoopCache: https://arxiv.org/abs/2611.24301
-   PackLoop: https://arxiv.org/abs/2611.30205
-   Meet the Future Halfway (MFH, training-free; authors also call it
    LoopAhead): https://arxiv.org/abs/2611.40037

**内部实验依据：** `agent_review_report_20261205.md`，更新于 2026-12-05
14:42（Asia/Shanghai）。历史结果、配置、审计和失败状态以该报告及其引用的原始实验工件为准。
