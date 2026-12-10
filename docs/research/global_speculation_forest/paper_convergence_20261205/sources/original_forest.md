# Loop Transformers：动态负载下的 Global Speculation Forest

> 研究思路整理 · 2026-12-03  
> 范围：Loop Transformer 自投机解码、跨请求 Forest 联合优化、动态负载 Serving。  
> 状态：研究设计与待验证假设，不是已经验证的算法或实验报告。

## 1. 核心思路

将每个请求的投机树（Speculative Tree）放入一个逻辑上的全局 Forest。在每个调度窗口，不再让各个请求独立决定保留多少 Draft、推进多少 Loop，而是从整个 Batch 的角度联合决定：

- 哪些请求需要更多投机预算，哪些请求应该收缩投机；
- 每棵树应该保留哪些路径、扩展多远、在哪些位置分叉；
- 已有候选应该继续推进、暂停、恢复，还是释放；
- 哪些候选节点可以共享一次物理执行中的模型权重与 KV Row 读取；
- 在请求到达、完成和 GPU 负载变化时，如何重新分配计算与显存预算。

**核心目标不是最大化 Draft 数量、树宽或单请求接受长度，而是最大化动态负载下单位 GPU 时间提交的有效 Token 数，并控制尾延迟。**

研究定位为高负载在线 Serving，最终以 SGLang 为基础。初始阶段不训练新模型、不设计新的 Drafter，复用现有候选生成机制；优先研究无损调度，允许受控质量损失的优化作为独立扩展，不与无损结果混报。

## 2. 为什么 Loop 的投机树值得特化？

### 2.1 与普通 AR Speculative Decoding 的差别

普通 AR 的经典投机解码通常先生成候选，再由 Target Model 对整个 Block 或 Tree 做并行验证。Loop Transformer 则需要执行多个 Recurrent Core Pass；WaveFront、LoopFill 等流水线方法把处于不同 Loop 深度的 Draft 和验证节点合入共享参数的执行批次。

这带来了两种特有机会：

1. **细粒度计算投资。** 一个候选可以只完成一部分 Loop，保留状态，之后再决定是否继续投入计算。不必把每个候选视作一次不可分割的完整验证任务。
2. **跨深度合批。** Draft 与验证共享 Recurrent Core 权重，可以一起执行；但不同 Loop 的精确 KV 可能不同，合批不等于 KV 读取也能共享。

同时，前缀错误会使依赖该前缀的后续 Hidden State 和 KV 失效。普通 AR Tree Verification 也存在废弃分支计算；Loop 的特殊之处是错误分支可能在多个调度轮次中逐步累积计算和状态，因此可以在验证完成之前调整其投资策略。

### 2.2 两类极端：WaveFront 与 LoopFill

```text
WaveFront：单路径                  LoopFill：多候选树

         P                                  P
         │                               ╱     ╲
         A                              A       X
         │                              │      ╱ ╲
         B                              B     Y   Z
         │                              │     │
         C                              C     W

如果 P 的最终输出为 X：            如果 P 的最终输出为 X：
A、B、C 的依赖计算失效。           A 子树失效，X 子树的兼容状态可保留。
                                  X 内部尚未被确认的 Y/Z 仍然有风险。
```

- 单路径的优势是额外计算少；缺点是命中失败时可能失去整条后缀的投机进度。
- 多分支能够提高正确路径覆盖率、降低重新启动的等待；代价是为最终不采用的分支支付计算与内存成本。
- 多 Token Suffix 可以在不增加分叉的情况下扩大前瞻范围（Horizon）。因此，树宽、前瞻长度和纠错频率必须独立讨论。

不能简单认为多分支一定比单路径快，也不能认为只有最终被选中的分支才有事前价值。分支是一种对未来不确定性的投资，关键是它的边际收益是否超过当前系统的机会成本。

### 2.3 为什么必须考虑动态负载？

LoopFill §5 的实验给出了直接动机：在 Huginn-3.5B 上，每请求 Draft Node Budget 从 16 提高到 64，B=1 的解码速度提升 19.5%，但 B=16 的端到端吞吐下降 43%（见 [LoopFill 原文](https://arxiv.org/html/2611.19649)）。这只是论文特定配置下的测量，不代表其他模型或负载的通用阈值。

同样的投机动作，在不同系统状态下价值不同：低负载时可能利用空闲算力隐藏串行等待；高负载时可能挤占其他请求的有效计算；长上下文时则可能因为复用已打开的 KV Row 而仍然值得执行。

PackLoop 进一步表明，问题并不只是“负载越大，投机越少”。物理执行布局能够改变投机的成本，因此必须同时考虑候选价值与 Row Packing，而不是只按 Batch Size 调整一个固定 N。

## 3. 统一 Forest 抽象

### 3.1 逻辑结构与物理执行必须分离

```text
               Global Forest（虚拟 Super-root）
                 /           |           \
            Request A    Request B    Request C
                 |           |           |
                 P           Q           R
                / \          |          / \
               a   b         d         f   g
               |   |         |         |
               c   e         h         i

                         ↓ 全局预算与调度 ↓

        可执行 Node × Loop Step / KV Row Bundle
                         ↓
              GPU 共享执行批次（物理层）
```

不同 Request 的真实 Prefix、Token 依赖和 KV Lineage 保持独立。虚拟 Super-root 仅是全局管理抽象，不代表可以将不同请求的相同 Token 合并计算。只有同一真实前缀下的相同候选、且计算语义一致时，才可以考虑合并节点和复用状态。

### 3.2 节点状态

每个投机节点记录：

| 字段 | 含义 |
|---|---|
| Request ID / Node ID / Parent ID | 请求归属与前缀依赖 |
| Token / Position | 候选 Token 与序列位置 |
| Source | Shallow Readout、Suffix Retrieval 等来源 |
| Loop Progress $r_v$ | 已完成的 Recurrent Core Pass 数 |
| Local / Path Survival | 局部命中概率及整条祖先路径的生存概率估计 |
| Hidden State Slot | 已完成计算状态的物理索引 |
| KV Lineage / Version | KV 深度、精确性及依赖前缀标识 |
| Status | Ready、Running、Paused、Complete、Evicted |
| Remaining Work | 剩余计算及提交依赖 |
| Descendant Exposure | 依赖该节点的已有状态和未来计算暴露 |

需要严格区分四个量：

- Tree Depth：未来 Token 的前瞻长度；
- Branching Width：同一个 Parent 的候选数；
- Loop Progress：一个节点已执行的循环深度；
- Physical Row Width：同一 Request × Loop Row 里可以合并执行的候选位置数量。

这四个量不能互相替代。

### 3.3 调度基本操作

| 操作 | 含义 |
|---|---|
| EXPAND | 增加候选节点、扩展后缀或分叉 |
| ADVANCE | 为兼容的节点执行下一次 Loop |
| CHECK | 用可获得的中间 Readout 更新概率、判断冲突 |
| VERIFY / RESOLVE | 优先推进尚未确认的父前缀至精确验证所需深度 |
| PAUSE / RESUME | 保留已有状态但改变后续执行资格 |
| PRUNE / EVICT | 删除无价值子树或回收投机状态 |
| COMMIT | 按 Target 语义提交正式 Token，并保留匹配路径上的有效状态 |

所有动作必须满足模型依赖：祖先 Token 序列与相应深度的 KV 必须可用，候选路径的可执行集合不能破坏前缀闭合性。暂停一个祖先节点时，其后代只有在当前所需依赖已就绪的情况下才能执行。

## 4. 算法主线：联合分配投机计算预算

### 4.1 从 Per-request Top-N 到 Batch-level Allocation

传统方案为每个请求分配相同或独立的节点预算 $N_i$，每棵树分别 Top-N。我们希望在一个共享预算下选择异质的节点集合：

$$
\mathcal{F}=\bigcup_{i\in\mathcal{R}}\mathcal{T}_i,
\qquad
\sum_i |S_i|\le N_{\mathrm{global}}.
$$

全局节点上限只是最简单的第一版。最终需要同时限制本轮执行 Cell、KV 读取成本、驻留状态显存和实际 Step 时间。不同请求应获得不同预算，而不是先平均分配，再分别剪枝。

```text
相同的全局节点预算 12（仅为示例）

                  Request A    Request B    Request C
Per-request         4            4            4
Forest              7            3            2

当负载、候选质量或 KV 状态变化时，分配可以变成 2 / 6 / 4。
```

高接受率、可复用状态多、具有廉价执行 Row 的请求，可能更值得投机；低接受率、缺乏可执行候选或必须打开昂贵 KV Row 的请求，可能更适合保守流水线。但必须保证所有活跃请求的精确主路径持续推进，不能让短期投机收益压制请求公平性或 SLO。

### 4.2 统一目标与成本模型

设 $S_t$ 为当前系统状态，$\mathcal A_t$ 为本轮选中的动作集合。初步目标是在滚动窗口内最大化：

$$
\max_{\mathcal A_t}
\frac{\mathbb E[\sum_i w_i\,\Delta Y_i\mid S_t,\mathcal A_t]}
{\widehat T_{\mathrm{GPU}}(\mathcal A_t\mid S_t)}.
$$

- $\Delta Y_i$：窗口内预期提交的正式 Token，而不是 Draft Token。
- $w_i$：与请求等待时间、SLO 紧迫度有关的权重；无权重版本用于纯吞吐对照。
- $\widehat T_{\mathrm{GPU}}$：根据实际执行形状预测的 GPU wall time，包含必要的 Readout 等成本。

约束：精确提交语义、依赖就绪、显存容量、每请求最低推进保障、执行窗口长度与尾延迟。

在短窗口无法直接观测提交收益时，可以用“预计未来减少的关键路径等待 / 可复用进度”作代理，但必须用实际 Goodput 验证，不能把预期复用 Loop 数等同于时间节省。

一种候选动作评价方式是：

$$
U(a\mid S)=\mathbb E[\Delta V_{\mathrm{commit}}(a\mid S)]
-\lambda_t\Delta C_{\mathrm{GPU}}(a\mid S)
-\mu_t\Delta M(a\mid S)-\nu_t\Delta D(a\mid S).
$$

其中 $\Delta V$ 是未来提交或关键路径收益，$\Delta M$ 是新增状态占用，$\Delta D$ 是对其他请求等待和尾延迟的影响。各权重须经过量纲统一和负载校准。这是拟议的优化框架，不是已经证明有效的打分函数。

### 4.3 不同负载下的预期策略

| 系统状态 | 可能采取的策略（待验证） |
|---|---|
| 低负载、权重加载主导 | 扩大 Horizon，利用空闲计算容量维持更多高价值备用分支 |
| 中负载 | 依据候选质量、执行进度和 Row 边际成本，在请求之间迁移预算 |
| 高负载、计算饱和 | 优先精确主路径与高收益候选，减少低价值树扩张和无效深层计算 |
| 高负载、KV 带宽主导 | 优先复用已读取 Row，避免为少量投机节点开启额外长上下文 Row |
| 突发到达或显存压力 | 收缩投机预算，暂停或回收低价值状态，保证新请求准入与公平推进 |
| 负载回落 | 恢复仍然有效的暂停状态，重新利用空闲 GPU 容量 |

调度信号不能只用活跃请求数。还需观察排队请求、到达率、Prefill/Decode 压力、可运行节点、GPU 时间、KV/显存压力和验证积压。

## 5. Loop 特化机制：分支价值、计算进度与回滚风险

### 5.1 之前讨论的 A/B 问题

假设同一个尚未确认的 Prefix P 有两个候选：

```text
                 P（已执行到 Loop 2）
              /                         \
    A：较高置信度                    B：较低置信度
       │                                │
       A1                               B1
      /  \
     A2  A3
     │
     A4
```

A 已经有较多后缀计算，B 的后缀很少。如果 A 被拒绝，已有的 A 子树状态会失效；但这不意味着应当继续扩展 A，也不意味着计算 B 可以挽回 A 已经浪费的工作。

**已执行的计算是沉没成本。** 决策应比较从当前时刻开始的增量收益：

- 继续 A：命中时可能提高提前完成的 Token 数，但会增加新的错误暴露；
- 暂停 A 的扩展：保留已有兼容状态，避免错误风险持续放大；
- 投入 B：当 A 失败且 B 命中时，可能减少重新启动的关键路径等待；
- 推进 P 的验证：一次新的父节点 Readout 可以同时更新 A、B 的可信度，并减少未来盲目投资。

所以真正的权衡不是简单的“高置信度优先”或“已算得多优先”，而是 **未来可复用价值 vs. 新增计算风险 vs. 机会成本**。

### 5.2 生存概率与回滚暴露

对路径上的节点 $v$，可估计其最终进入正式输出前缀的概率：

$$
p_{\mathrm{survive}}(v)=\prod_{u\in\operatorname{path}(v)}
P(u\text{ 被采用}\mid\text{祖先正确},\mathcal I_t).
$$

这是一种条件概率分解；实现时需要校准预测，不应直接把 Shallow Softmax 概率当成 Full-depth 接受概率。候选来源、跨 Loop 的预测一致性、Logit Margin 等可以成为特征。

回滚风险分为两个口径：

- 已有暴露：$(1-p_v)W_{\mathrm{past}}(v)$，用于描述风险和统计历史浪费，不作为可追回收益；
- 未来暴露：$(1-p_v)W_{\mathrm{future}}(v)$，用于估计继续扩展时新增的预期无效工作。

备用分支的收益应估计为其命中时减少的重启等待，而不是主分支已完成的计算量。优先验证也需要计入提前打开 KV Row 的代价，以及中间预测仍可能出错的风险。

### 5.3 渐进式 Loop 投资（候选机制）

保留三个概念上的执行等级：

| 等级 | 行为 |
|---|---|
| Primary | 当前收益较高的路径，持续获得 Loop 执行预算 |
| Shadow | 保留少量兼容计算状态，达到动态投资上限后暂停 |
| Dormant | 仅保留候选描述或最小元数据，不继续执行 |

以总深度 T=4 为例，可以在同一个父前缀下保留 A、B、C，但只让它们分别完成 3、2、0 次 Loop。真实可达进度由依赖、当前父节点进度和执行布局决定。这不是固定参数，也不要求所有分支获得同等计算。

随着反馈与负载变化，分支可以在不同等级之间转换。父节点精确确认后，只保留命中路径的兼容状态；若所有候选均未命中，则创建正确节点继续执行。

需要注意：LoopAhead 已经有 Pause/Resume，LoopFill 已经按轮选择 Top-N 节点，LoopSpec 也有备用 Proposal。因此异构深度和暂停本身不能作为 novelty。我们要验证的是全局预算下、考虑回滚风险和真实执行成本的投资策略是否优于这些机制的强组合。

### 5.4 中间检查：辅助机制，而非研究主线

Loop 有天然的中间 Readout，允许在 L1、L2、L3 更新候选判断，L4 最终精确提交。以四轮模型举例：

- L1：产生初始候选，可按预算保留较宽但较短的探索；
- L2：更新置信度，决定是否继续扩张、暂停或恢复；
- L3：根据剩余验证成本和依赖暴露，在扩张、等待与优先确认之间选择；
- L4：以精确 Target 输出为准提交或回滚。

这只是一个示例，不代表每个模型都必须逐层 Readout 或执行同样的检查。额外 LM Head、采样与调度开销需要测量。

**之前已经确定：提前检查可以保留为候选优化，但不要把它升级为主线。** 真正的主线仍是动态负载下整个 Forest 的预算与执行联合优化。尤其在 A/B 例子中，应检查产生两条候选的父前缀 P；中间检查的价值主要是避免未来无效计算，而不是恢复已经损失的计算。

## 6. GPU 执行：Forest 必须感知 KV Row 与真实 Batch 成本

### 6.1 从 Node Budget 走向 Row-aware Budget

PackLoop 的重要启示是：对于其精确 Loop-specific KV 布局，一次 Attention 读取的关键单位为同一个 Request × Loop 的 Row，而非单个 Draft Token。

```text
候选就绪任务（示例）

Row A,L1 : [a1, a2, a3]  ← 已计划读取，可尝试增加兼容 Q
Row A,L2 : [b1]
Row B,L1 : [c1, c2]
Row C,L3 : [d1]          ← 新开 Row 可能需要额外长 KV 读取
```

同一 Row 内、共享真实前缀的多个 Q 有机会复用 KV 读取，但分叉后的专属 KV、Tree Attention Mask、写入和额外 GEMM 仍然有成本。不能假设新增任意节点是免费的，也不能把不同请求的 Row 当成同一份 KV。

因此应该从单节点排序进一步转向 **Row Bundle Selection**：

1. 先为各请求安排必要的精确推进任务；
2. 识别本轮已经计划打开的 Row；
3. 优先考察能填充这些 Row 的合法高价值候选；
4. 再判断是否值得开启新的 Row 或额外执行批次；
5. 根据真实边际成本决定扩张或收缩，而非只看分支概率。

### 6.2 成本模型不能简单相加

对于候选动作或 Row Bundle $G$，定义：

$$
\Delta C(G\mid B)=\widehat T(B\cup G)-\widehat T(B).
$$

同一个 G 在不同 Batch B 中的成本可能完全不同。实际 Runtime Profile 至少应覆盖：

- 实际 Cell 数、不同 Loop 深度分布、Row 数与 Row Width；
- Prefix 长度、精确 KV 读写量、树形 Mask 与非共享 KV；
- Recurrent Core、Readout、调度、CUDA Graph Bucket 的时间；
- 当前 GPU 是权重加载、计算还是 KV 带宽主导。

第一版可以用实测查表和简单 Greedy 选择 Row Bundle，不需要先设计复杂优化器或新 Kernel。后续只有当现有 Attention Backend 无法支持合理的混合节点布局时，再考虑特化。

### 6.3 KV 优化的边界

不同 Loop 的精确 K/V 可能不同，参数共享不意味着 KV 共享。第一阶段保留精确 KV 语义，只研究合法的 Row Packing、缓存索引与状态生命周期。LoopCache 式近似 Draft KV、跨深度 KV 共享或精确分支重建可以作为后续独立机制；必须验证是否改变最终 Target 输出以及是否引入额外重算。

## 7. 在线调度流程（最小版本）

在每个共享 Recurrent Core 调度窗口（不是必须等待整个请求完成一个完整 Loop 周期）执行以下逻辑：

```python
while serving:
    admit_requests_and_prepare_prefill()
    forest.update_ready_nodes_and_dependencies()
    forest.apply_completed_readouts_and_exact_commits()
    forest.invalidate_stale_descendants()

    load = observe_queue_gpu_kv_state()
    mandatory = select_required_exact_progress_and_fairness_work()

    candidates = enumerate_legal_speculative_actions(forest)
    groups = group_compatible_actions_into_kv_row_bundles(candidates)

    # First version: greedy marginal utility with a measured cost table.
    batch = mandatory
    while budget_remaining(load, batch):
        group = select_best_feasible_marginal_gain(groups, batch, load)
        if group is None or not has_positive_expected_gain(group, batch):
            break
        batch = add_and_update_marginal_cost(batch, group)

    pause_or_evict_low_value_states_if_needed(forest, load)
    execute_shared_recurrent_batch(batch)
    record_execution_and_commit_events()
```

实现原则：上层负责候选和执行选择，统一 Loop Executor 负责 GPU 计算；精确验证、KV 正确性与状态回收由 Runtime 提供。不要让不同论文的 Baseline 因各自底层 Kernel 或模型实现而失去可比性。

## 8. 与已有工作的关系及 Novelty 边界

| 工作 | 可以复用的思想 | Forest 研究必须额外证明的内容 |
|---|---|---|
| WaveFront | 单链异步流水线 | 动态预算与分支投资是否优于简单流水线 |
| LoopSpec | 有限备用候选 | 跨请求预算与备用分支的边际价值 |
| CopyLoop | 多 Token Context Draft | 在同一候选来源下，联合调度是否额外有效 |
| LoopFill | 多来源树、路径打分、Top-N | 是否优于强 per-request Top-N + 负载自适应预算 |
| LoopAhead | 中间反馈、暂停与恢复 | 是否优于相同反馈与状态复用下的独立树执行 |
| LoopSkim | 多级检查、提前纠错 | 剪枝频率不是主贡献；公平控制检查机制 |
| DAS-Wave | 浅层候选质量、并行 Refinement | 不以改变候选预测质量作为第一阶段收益来源 |
| LoopCache | 动态 Draft 与 KV 调度 | 联合预算与 KV 成本是否仍提供独立收益 |
| PackLoop | Row Packing、负载感知 Admission | 相同强物理布局下，跨请求、跨分支的联合分配是否有效 |

**仅仅把多个独立 Tree 放到同一全局队列、统一调整 N、增加树宽、做置信度剪枝、实现 Tree Attention，均不足以构成研究贡献。**

拟议的贡献是：在 Loop-specific partial progress 和 KV Row 成本约束下，建立全局投机投资决策，使系统在不同负载下自适应选择树拓扑、执行进度和物理执行布局。这是否是充分的 novelty，需要由强基线和后续文献对比确认。

## 9. 实验路线与 Go / No-Go

### P0：先验证机会，而非直接建设完整系统

利用统一 Baseline Runtime 记录真实候选、各深度 Readout、精确提交、状态失效、Row 布局和 GPU 时间。优先使用 Ouro-1.4B；之后扩展 Ouro-2.6B、Huginn-3.5B 等支持的 Loop 模型。

记录同一前缀下所有被提议的候选及其 Loop 进度，分析：

- 不同请求的投机收益是否存在足够大的异质性；
- 增加一单位投机预算的收益曲线是否随负载明显变化；
- 失败分支上的新增无效计算与 KV 成本有多大；
- Row Packing 能否在相同候选下改变边际执行成本。

在固定候选集合或可重放的合法执行轨迹上构造有未来信息的 Offline Oracle，估计联合调度的机会。Oracle 只能作为乐观机会估计，不能作为在线结果；改变候选路径导致的反事实执行，需要真实模型计算或可验证的 Trace 支持。

建议沿用此前讨论的初步筛选目标：若相同候选、相同物理布局下，Oracle 相对强自适应独立树仍不能提供约 15–20% 的潜在收益，应谨慎继续。该阈值是研究决策标准，不是已有实验结果。

### P1：逐步实现和消融全局调度

| 编号 | 对照方法 | 隔离的因素 |
|---|---|---|
| B0 | AR / WaveFront / CopyLoop | 基础无投机、单链、多 Token 链基线 |
| B1 | LoopFill 原始 Per-request Top-N | 树结构与原始剪枝 |
| B2 | 独立树 + Shared Batch + 调优的负载自适应 N | 强独立调度基线 |
| B3 | Global Node Budget，概率排序 | 单纯全局预算的收益 |
| B4 | B3 + Loop Progress / 增量回滚风险 | 部分计算投资的额外收益 |
| B5 | PackLoop 或同等 Row Packing + 强 Drafter | 强布局与候选基线 |
| B6 | Forest 联合预算 + Progress + Row-aware Selection | 完整候选方案 |

B2、B3、B4、B6 之间应尽量固定候选生成、Readout 频率、采样方式与后端；另外做 Width、Horizon、Checking Frequency 的独立消融。B5 需分别报告原算法与公平控制候选来源后的增强版本，不能用弱化的 PackLoop 代替强基线。

优先做真实 GPU Trace Replay 和 Static Batch，只有机会成立再接入 SGLang Continuous Batching。

### P2：验证动态负载 Serving

建议覆盖：

- 并发度 B=1/4/8/16/32，后续根据硬件容量扩展；
- 低负载、中负载、接近饱和、突发过载与负载回落；
- 平稳到达（如 Poisson）、Burst、阶跃负载；
- 混合上下文长度、生成长度、任务类型与 Draft 命中率；
- SpecBench、GSM8K/MATH、代码生成，以及长上下文任务。

主机与 GPU 时间、Prefill 干扰、准入规则、采样配置、模型参数和显存预算都应保持公平。对固定 N 和自适应 N 基线进行充分调参，尤其不能只与一个差的固定预算比较。

### P3：指标与验收

| 类别 | 指标 |
|---|---|
| 主指标 | Committed Tokens/s、SLO Goodput、饱和吞吐 |
| 延迟 | TTFT、TPOT/ITL、P50/P95/P99、请求端到端延迟 |
| 工作效率 | 执行的 Token × Loop Cell 数、废弃 Cell 数、每提交 Token 的 Cell 数 |
| 状态复用 | 提交时可保留的精确 Loop 进度、重启等待、暂停/恢复/淘汰次数 |
| 候选 | 正确路径覆盖率、Horizon、分支宽度、各来源命中率 |
| 内存 | KV Row/committed token、KV 读写字节、峰值状态显存 |
| 调度 | Batch GPU 时间、Row Width、等待时间、调度 CPU 开销 |
| 正确性 | Greedy Token/Logit 对照、KV 依赖检查；Sampling 分布正确性 |

注意区分一次共享 Core 调用与一个 Token × Loop Cell；两者都要记录。有效工作统计要在请求结束时对仍在途的候选进行一致处理，不能把未决状态直接当作已接受或已废弃。

Go：在相同候选/检查机制、充分调优的强独立树与 Row Packing 基线上，真实 GPU 与在线负载都显示可复现的吞吐或 Goodput 收益，并且不通过恶化尾延迟、正确性或显存预算换取表面加速。

No-Go / 收缩：如果收益主要来自更好的 Drafter、更多检查、更强 Kernel 或单独的 Row Packing；如果全局优化只在 Oracle 中成立；或调度与状态管理开销抵消收益，则停止扩大 Forest 系统，转向已定位的独立机制。

## 10. 最小可行研究路径与不做什么

第一版只需要在统一 Executor 中实现 Independent Trees → Global Budget → Progress-aware Selection → Row-aware Selection 四步。复用相同 Draft Provider、验证逻辑和内存管理，逐步打开变量。

暂不做：训练新 Draft Model、先设计复杂 Tree Search、引入大规模自定义 Kernel、无条件保留所有备用分支、跨请求共享非同源 KV、将多级检查单独包装为主创新。

本工作的核心科学问题可以凝练为：

> 在动态在线负载下，如何将多请求的 Loop 投机树视作共享资源竞争的 Forest，利用部分计算进度与 KV Row 的边际成本，联合决定每个候选的生存、扩展和执行预算，从而最大化有效 Token 的系统吞吐？

如果在相同 Draft 和相同执行布局下，这种全局分配无法显著优于强独立树调度，那么 Forest 本身就不应成为论文贡献。

## 参考工作

以下为此前讨论的相关工作入口，不是新的全面文献检索：

- [LoopSpec](https://arxiv.org/abs/2609.17184)
- [WaveFront](https://arxiv.org/abs/2609.23033)
- [CopyLoop](https://arxiv.org/abs/2610.38822)
- [LoopAhead](https://arxiv.org/abs/2610.21594)
- [LoopFill](https://arxiv.org/abs/2611.19649)（[实验及算法正文](https://arxiv.org/html/2611.19649)）
- [LoopSkim](https://arxiv.org/abs/2611.19896)
- [DAS / DAS-Wave](https://arxiv.org/abs/2609.34538)
- [LoopCache](https://arxiv.org/abs/2611.24301)
- [PackLoop](https://arxiv.org/abs/2611.30205)

文档说明：根据此前讨论重新组织；本轮复核了 LoopFill、PackLoop 与 LoopAhead 的公开论文信息及 LoopFill 的预算消融数字。公式、调度流程、实施顺序和验收阈值属于拟议研究设计，尚未经过代码实现或实验验证。
