# Loop Transformer：从 Draft 拒绝规律到动态负载下的 Depth–Breadth Forest 优化

> 日期：2026-12-03  
> 研究方向：Loop Transformer 自投机解码 / 高负载在线 Serving  
> 状态：已有诊断实验支持的研究假设，尚未验证端到端性能。  
> 本文是对 `loop_rejection_report.html` 及此前 Global Speculation Forest 讨论的总结，可作为后续研究 Agent 的任务说明。文中的算法和实验规划为建议，不是原报告已实现的功能。

## 1. 核心思想

此前的 Forest 思路是在每个调度窗口内，从整个 Batch 的角度对所有 Request 的投机树联合分配预算、剪枝和调度。

新的诊断实验提示：不能仅仅研究如何剪掉一棵已经生成的树，更应该研究**什么时候生成树、什么时候分叉、什么时候先让父节点继续经过更多 Loop，获得更成熟的预测再生成子节点**。

对于一个尚未被完整目标模型确认的父节点，至少有三种选择：

- **Extend**：沿当前最可能的候选继续扩展单链，利用提前执行隐藏后续延迟。
- **Fork**：在少数有竞争力的候选之间增加备用分支，减少最终预测切换时的重新启动等待。
- **Wait**：暂缓后缀扩张，父节点继续完成本来就需要的 Recurrent Core 计算；到更深的 Readout Checkpoint 再决定如何扩展。

这三种选择形成 Loop Transformer 特有的 **Depth–Breadth Tradeoff**：预测产生得更早，可以获得更长的投机提前量；预测产生得更晚，通常更准确，可以用更窄的候选集合获得类似覆盖率；更宽的树则以额外计算与显存换取覆盖率。

研究的最终目标不是最大化 Top-K 覆盖率、Acceptance Rate 或单请求 Draft Length，而是：

$$
\max\ \frac{\text{Committed Target Tokens}}{\text{Wall-clock Serving Time}}
$$

同时控制尾延迟、显存和请求公平性。GPU 时间、有效 Loop Work 等用于解释吞吐变化，不应与端到端时间混为同一个指标。

### 与原 Forest 思路的关系

原 Forest 强调在多个请求之间重新分配已有候选的资源。本次思路把优化决策向前推进：将 **Draft Readout Depth、Branch Factor、Horizon、已有节点的 Loop Progress** 一起纳入资源分配。

不需要重新设计或训练 Draft Model。优先复用模型原生中间预测、现有上下文 Suffix Provider 和统一 Loop Runtime。第一阶段先做无损 Greedy，随机采样与有损早退作为独立扩展。

## 2. 诊断实验：已经知道什么？

### 2.1 实验设置

原报告使用同一个给定前缀，比较中间 Loop 的预测与完整目标深度的预测。

| 项目 | Ouro-1.4B | Huginn-0125 (3.56B) |
|---|---|---|
| Target Depth | R4 | R32 |
| Draft 检查点 | R1/R2/R3 | R1/R2/R4/R8/R16/R24 |
| 语料 | WikiText、C4、GSM8K，各 6 个来源 | 同左 |
| Teacher Forcing | 校准 576 位、确认 576 位，共 1,152 位 | 同左 |
| 原生贪心 AR 验证 | 18 个来源，共 288 位 | 3 个确认来源，共 24 位 |
| 精度 | GPU FP32 | GPU FP32 |

定义 $p_r(\cdot\mid P)$ 为给定前缀 $P$ 下第 $r$ 轮 Readout 的分布，$p_R$ 为目标深度的分布。对 Greedy，拒绝事件为：

$$
\arg\max_x p_r(x\mid P)\ne\arg\max_x p_R(x\mid P).
$$

这里的“拒绝”是同前缀下的预测不匹配，不是实际投机流水线中发生的整条路径回滚。报告尚无真实 Serving 吞吐测量。

### 2.2 最简单的风险信号已经具有较强区分能力

Top-1 和 Top-2 的概率差：

$$
m_r=p_r(x_1\mid P)-p_r(x_2\mid P)
$$

通常越小，Top-1 最终被拒绝的风险越大。使用负 Margin 对拒绝样本进行排序，在确认集 TF 上获得如下 AUROC：

| 模型 | Draft Depth | Margin AUROC |
|---|---|---:|
| Ouro | R1 / R2 / R3 | 0.888 / 0.898 / 0.908 |
| Huginn | R1 / R2 / R4 | 0.696 / 0.763 / 0.812 |
| Huginn | R8 / R16 / R24 | 0.857 / 0.882 / 0.898 |

其他有价值的信号是上一检查点的 Top-1 是否翻转，以及两次 Readout 分布的 Total Variation（`prev_tv`）。例如 Huginn R16 上，发生 Top-1 翻转的拒绝率为 43.8%，未翻转为 2.7%，但翻转组只有 16 个位置。

**设计启发：** 优先从 Margin 和必要的跨深度反馈开始，不急于训练复杂的 Risk Predictor。AUROC 只证明排序有一定效果，不等于概率已经校准；R24 等拒绝样本很少的深度尤其要谨慎。

### 2.3 Top-2 是最值得先研究的额外分支

报告中的 `rank_dist` 是以 Top-1 已被拒绝的位置为分母。为比较不同策略，应换算成全体位置的覆盖率。

设 $e_r$ 是 Top-1 拒绝率，$c_{r,k}$ 是被拒绝时目标 Token 位于 Top-k 的条件概率，则：

$$
C_{r,k}=1-e_r+e_r c_{r,k}.
$$

以下结果按确认集的 576 个位置与报告的排名分布重新计算，百分比取两位小数（排名统计的原始百分比有舍入）。

| 模型与深度 | 拒绝数 / 576 | Top-1 覆盖率 | Top-2 覆盖率 | Top-5 覆盖率 |
|---|---:|---:|---:|---:|
| Ouro R1 | 214 | 62.85% | 73.26% | 83.16% |
| Ouro R2 | 100 | 82.64% | 92.36% | 96.53% |
| Ouro R3 | 26 | 95.49% | 98.78% | 99.83% |
| Huginn R1 | 393 | 31.77% | 42.36% | 56.60% |
| Huginn R2 | 296 | 48.61% | 63.72% | 75.17% |
| Huginn R4 | 196 | 65.97% | 80.38% | 91.49% |
| Huginn R8 | 73 | 87.33% | 95.31% | 98.78% |
| Huginn R16 | 22 | 96.18% | 98.78% | 99.83% |
| Huginn R24 | 8 | 98.61% | 99.83% | 99.83% |

其中 Ouro R2 和 Huginn R8 的 Top-2 分别比 Top-1 增加 9.72 和 7.98 个百分点；Top-5 再比 Top-2 增加约 4.17 和 3.47 个百分点。

**设计启发：** 首轮实现只需要支持单链和选择性双分支。Top-3/Top-5 保留为对照实验，不直接作为主策略。覆盖率提高不代表必然提速，因为备选分支需要实际推进 Loop 并保存状态。

### 2.4 不确定性越高，不一定越值得扩树

Ouro 确认集上，按 Draft 的 Shannon Entropy $H_r=-\sum_x p_r(x)\log p_r(x)$ 分桶，在 Top-1 已被拒绝的位置中，目标 Token 的 Top-5 覆盖如下：

| Entropy 区间（nats） | R1 被拒数 | R1 Top-5 | R2 被拒数 | R2 Top-5 |
|---|---:|---:|---:|---:|
| H < 3 | 8 | 100.0% | 19 | 100.0% |
| 3 ≤ H < 6 | 16 | 93.8% | 34 | 94.1% |
| 6 ≤ H < 9 | 38 | 73.7% | 29 | 72.4% |
| H ≥ 9 | 152 | 43.4% | 18 | 44.4% |

H ≥ 9 是 Ouro 的极浅层近均匀分布塌缩现象，不是 Huginn 的通用熵阈值。Ouro R1 的 214 个拒绝中有 152 个属于这一档。Huginn 的 SandwichBlock 后归一化与 Coda 读出则没有呈现相同的平塌缩现象。

由此提出一个可验证的三态策略：

| 当前预测状态 | 候选策略 |
|---|---|
| 高置信、低风险 | Extend：沿 Top-1 投机 |
| 少数候选竞争、Top-2 有明显价值 | Fork：选择性创建备用分支 |
| 分布尚未收敛、目标落在长尾的风险高 | Wait：延后扩张、等待更深 Readout |

这只是从观测推出的假设，不是已拟合的分类器，也不意味着高熵一定等待最优。实际选择需要考虑剩余 Loop、提前量、Context Copy 命中机会和 GPU 边际成本。

### 2.5 中间预测不保证单调收敛

Huginn 在 R1、R2、R4、R8、R16、R24 六个检查点上，有 81/576 = 14.1% 的位置存在相对 R32 的非单调匹配轨迹，即曾经预测正确，之后又变成错误。Ouro 对应比例约 1.4%。

因此不能把更深 Loop 的 Readout 当成最终正确性证书。中间预测变化可用于降低分支优先级、暂停后缀扩张或触发重新评估，但立即删除旧路径可能误杀最后会被接受的候选。

如需保留备用状态，初始只考虑有界 Shadow，不无限维护历史分支。暂停、恢复和淘汰必须经过严格的前缀与 KV 版本检查。

### 2.6 Readout 本身的成本不能忽略

- Ouro：不运行 LM Head 的原生 gate 与隐状态特征组合，在 R1/R2 的确认集 TF AUROC 达到 0.835/0.831。可以探索在已知不可靠的阶段跳过无意义词表投影。
- Huginn：纯隐状态多变量模型在固定深度的 AUROC 约 0.44–0.58。有效信号主要来自官方 Coda + LM Head 的输出分布。

因此不应先验地要求每个 Loop 都做 Readout。第一轮固定少数检查点并测量其成本：Ouro R1/R2/R3；Huginn R4/R8/R16/R24。检查点的选择也需要后续调优。

原报告中 H < 0.5 nats 的确认集拒绝计数为：Ouro R1/R2/R3 分别 0/119、0/145、0/153；Huginn R1 为 3/14、R2 为 1/26，R4/R8/R16/R24 分别 0/72、0/137、0/168、0/167。有限样本的零拒绝不能视作提前提交的正确性保证。报告概览中的 0.8%/1.4% 是另一项高置信拒绝统计，不是上述低熵分桶的条件拒绝率。

## 3. 核心研究问题：Breadth 和 Recurrent Depth 能否相互替代？

最有说服力的现象是 Huginn R8 Top-2 与 R16 Top-1 的单位置覆盖率接近；Ouro R2 Top-2 与 R3 Top-1 也提供了类似但并不完全相等的对照。

| 动作 | Huginn 单位置覆盖率 | 特点 |
|---|---:|---|
| R8 Top-1 | 87.33% | 早启动，额外分支少 |
| R8 Top-2 | 95.31% | 早启动两个候选，备选计算开销增大 |
| R16 Top-1 | 96.18% | 晚启动单候选，覆盖率近似 R8 Top-2 |
| R8 Top-5 | 98.78% | 更宽的早期树 |
| R16 Top-2 | 98.78% | 更深的 Readout，较窄的树 |

以 R8 Top-2 与 R16 Top-1 为例：

```text
父节点 Loop 深度              R8                R16               R32
                              |                  |                 |
Early Fork:                   +-- A -----------> A 的后续状态 ----> |
                              +-- B -----------> B 的后续状态 ----> |
                              |                  |                 |
Wait:                         +-- 父节点继续 ----+-- B ----------> |
                                                 |                 |
                                              更成熟预测       Target Commit
```

父节点 R9–R16 本来就是完整验证所需的计算。等待更深 Readout 主要牺牲子节点的提前计算时间，而不是在父节点上重复做一份八轮计算（前提是使用同一精确执行轨迹）。在每个全局 Step 都推进父节点一次的理想情形下，等待八个父节点 Loop 会减少相应的潜在子节点提前量；真实调度下则受依赖、Batch 和 GPU 时延影响。

**核心假设 H1：** 在相同的投机资源预算下，部分早期宽树可以用更深的窄树代替，减少无效 Loop Work，同时维持足够的有效前瞻长度。

**核心假设 H2：** 动态负载改变额外分支的机会成本，使同一个局部预测状态在不同 Serving 状态下对应不同最优动作。

**核心假设 H3：** 祖先的不确定性会同时影响整个后缀的计算价值，因此决定是否扩张或继续推进后缀，应考虑祖先状态，而非孤立地为每个节点排序。

上述三个假设均需通过真实投机轨迹和 GPU 时间数据验证。

## 4. 如何嵌入 Global Speculation Forest？

### 4.1 逻辑结构

每个请求拥有独立的已提交 Prefix、候选树及 KV State；Forest 只是跨请求的统一资源管理视图，不共享不同前缀的 Hidden State 或 KV。

```text
                      Global Forest
                   /       |       \
             Request A  Request B  Request C
              高置信      两候选竞争    尚未收敛
                 P           Q           R
                 |          / \          |
                 A         X   Y       继续 Loop
                 |         |   :       等待检查点
                 B         Z  Shadow

              Extend       Fork         Wait
```

统一节点元数据至少记录：request_id、parent_id、token_id、position、draft_source、loop_progress、最后一次 Readout 深度及 Top-k、margin、entropy、hidden_state_slot、kv_ref/kv_version、运行状态。实际张量由 GPU State Bank 和 KV Manager 管理。

### 4.2 节点价值不是其自身的置信度

设 $E_u$ 为节点 $u$ 对应的候选最终与目标输出一致的事件，则某个后代节点能够存活需要其所有祖先都匹配：

$$
P_{\mathrm{survive}}(v\mid\mathcal F)=P\left(\bigcap_{u\in path(v)}E_u\mid\mathcal F\right).
$$

可利用概率链式法则分解为条件概率的乘积；不能将各节点的局部 Margin 或未经校准的 Top-1 概率直接相乘当作真实生存概率。

对于一个已经拥有很多后缀节点的祖先，新的 Readout 可能一次改变所有后代的执行价值。这是 Loop 中间深度反馈与树拓扑结合的意义。

但已经完成的计算属于沉没成本。若主分支 A 被拒绝，给备用 B 分配预算不能让 A 已经浪费的计算恢复。决策应根据 B 未来可能减少的启动等待、重算和提交延迟，而不是直接把 A 的全部历史计算量算成 B 的收益。

### 4.3 调度目标与初始算法

在每个调度窗口内，确保所有可服务请求的必要目标计算获得资源。对剩余投机预算，比较不同请求的 Extend、Fork、Wait 及已有节点继续推进等动作。

可采用增量目标：

$$
\max_{\mathcal A}\ \Delta V(\mathcal A)-\lambda_t\Delta C_{GPU}(\mathcal A)
$$

其中 $\Delta V$ 表示相对于基准动作的预期有效提交进度或所节省的关键路径等待，$\Delta C_{GPU}$ 为增加动作后的 GPU 时间，$\lambda_t$ 代表当前计算资源的机会成本。两者单位需统一；这只是优化问题表达，第一阶段不要求拟合复杂函数。

初始可使用查表式决策：根据模型、Readout Depth、Margin/Entropy 分桶估计命中率；根据 GPU 实测的 Batch、Query/Cell 数、KV Row 数、上下文长度等估计动作的边际耗时。最终对比必须使用真实运行时间，不将 Loop Pass 数直接等同于 GPU Time。

```python
# 概念伪代码：不是现成实现
while engine.has_work():
    admit_arriving_requests()
    consume_completed_step_events()
    commit_full_depth_outputs_and_release_invalid_states()

    mandatory = get_ready_target_work_with_fairness()
    candidates = []
    for req in active_requests:
        # 仅使用已获得的中间信息，不读取未来目标答案
        for frontier in req.ready_frontiers:
            candidates += legal_extend_fork_wait_actions(frontier)
        candidates += legal_resume_or_advance_actions(req)

    optional = allocate_global_budget(candidates, mandatory, gpu_profile,
                                      kv_capacity, load_state, latency_budget)
    # Wait 只延后候选扩张，不阻止父节点必要的精确验证计算
    batch = build_compatible_batch(mandatory, optional)
    execute_recurrent_step_and_selected_readouts(batch)
```

### 4.4 负载适配的预期行为

- 低负载：额外 Query 的边际成本较低时，可以早启动更长的路径，或给有希望的备用分支少量 Loop Progress。
- 高负载：当额外投机占用本可执行其他请求必要计算的资源时，收缩低收益树；尚未收敛的节点可以等待更深 Readout，优先服务高收益请求。
- 长上下文：即使负载高，如果若干节点能够复用同一个 Request × Loop 的 KV Row 读取，额外候选的边际成本仍可能较低。不能用“负载高就全局固定 Top-1”代替成本判断。

需保障请求不会因为长期高熵、低置信度或低投机收益而饥饿。负载感知应作用于可选投机，而非无限延迟必要验证。

## 5. 正确性与随机采样

第一阶段采用 Greedy，只有完整目标深度、正确前缀和兼容 KV 状态下的目标 Readout 才能提交 Token。中间检查只改变执行资源分配，不提前结束 Target Verification。

对于标准单候选的无损随机投机采样，令 $p=p_R$、$q=p_r$ 为同前缀下经采样变换后的目标与草稿分布：

$$
P_{reject}=\tfrac12\|p-q\|_1,\qquad
p_{res}(x)=\frac{[p(x)-q(x)]_+}{\sum_y[p(y)-q(y)]_+}.
$$

报告中 Ouro R2 和 Huginn R8 的温度 1.0 正残差 Top-5 覆盖质量分别为 60.3% 和 64.5%，与贪心被拒目标 Top-5 覆盖 80.0% 和 90.4% 有明显差别。因此 Greedy 下窄分支有效，不等于随机采样下同样有效。

窄候选集合本身不必然有损：可以通过正确的完整目标采样及未命中回退维持分布。若采用 Fixed Gumbel 等耦合采样或多候选拒绝采样，必须单独验证算法的目标分布与随机数语义；不可直接将 Greedy 排名规则当成采样接受规则，也不可截断残差分布后声称无损。

## 6. 最小实验路线（按顺序推进）

### P0 — 条件 Depth–Breadth 曲线与真实成本

**目的：** 证明早期宽树与较晚窄树存在可用的成本—收益替代关系，而不是只比较无条件 Top-K 覆盖率。

- Ouro 深度 1/2/3；Huginn 深度 4/8/16/24；K=1/2/3/5。
- 扩大独立来源及原生 AR 轨迹，按来源划分校准与测试，不随机拆分相邻 Token。
- 对每个深度分别按 Margin、Entropy 分桶，统计 Top-1/2/5 覆盖、各排名的增量收益、下一检查点预测变化率；同时报告分桶样本数和不确定区间。
- 用 GPU 实测不同 Batch、Row、上下文长度下 Core Pass、Readout、分支状态创建与回收的耗时。部署精度使用 BF16 等实际目标配置，并与 FP32 诊断区分。
- 可先构造局部配对：同一个父节点在 R8 Top-2 与 R16 Top-1 的实际可启动时刻、额外子节点 Loop 数以及最终复用进度。

输出：覆盖率曲线、分桶条件曲线、Readout 开销、候选策略的有效收益—实际时间 Pareto Frontier。不能把两组接近的覆盖率直接称作性能等价。

### P1 — 真实投机流水线轨迹

**目的：** 检查同前缀诊断规律是否能迁移到真实的未验证 Prefix 和候选 Tree。

基于统一 Baseline Runtime，先实现或复用 WaveFront、LoopSpec/CopyLoop，再引入 LoopFill 或最小二叉树对照。保持模型、权重、KV 语义、采样模式、GPU 后端和 workload 一致。

每个节点记录：

```text
request_id, node_id, parent_id, position, source
created_at_step, draft_depth, top_k, margin, entropy
ancestor_chain, ancestor_validation_status
loop_progress, state_slot, kv_version, active_descendants
readout_count, core_passes, gpu_batch_id, row_id
final_outcome, committed_at, invalidated_at, invalidation_cause
reused_loop_passes, wasted_loop_passes, restart_delay
```

重点分析：

- 局部 Margin 与最终路径存活率的关系；
- 不同祖先错误位置造成的真实无效 Loop Work 与延迟；
- 备用分支被接受时实际复用多少状态，而不只是候选 Token 命中；
- 中间预测翻转后，旧分支最终是否会重新有效；
- 不同 Readout 频率的额外耗时与减少的错误后缀计算。

最终建立可复现的 trace replay 和在线真实 GPU 对照。Trace 只能作为筛选工具：未记录的反事实候选需重新执行，不能用 oracle 的未来信息驱动部署策略。

### P2 — 最小策略消融，再接入动态负载 Forest

保持相同候选来源与必要验证语义，以独立变量比较：

| 策略 | Draft Depth | Branch Factor | 作用 |
|---|---|---|---|
| B0：原生 AR | Full | 无 | 正确性与吞吐基线 |
| B1：WaveFront 风格固定单链 | 固定，可调优 | 1 | 基础流水线 |
| B2：固定双分支 | 固定，可调优 | 2 | 额外候选覆盖 |
| B3：单链 + 多级检查 | 固定检查点 | 1 | 排除提前纠错的独立收益 |
| B4：Margin-gated Fork | 固定 | 1 或 2 | 单纯置信度扩树 |
| B5：Depth-only | 动态检查点 | 1 | 等待更深预测的收益 |
| B6：Depth–Breadth | 动态 | 0/1/2（0 指暂缓扩张） | 检验联合决策 |
| B7：Global Depth–Breadth Forest | 动态 | 0/1/2 | 跨请求预算与物理执行成本 |

额外保留充分调优的 LoopFill、LoopSpec、LoopSkim、PackLoop 等对应强基线；如果只能移植论文的部分机制，应明确标记为简化实现，不能冒充完整原版。

先固定 Horizon 和 Readout 频率隔离宽度/深度效应，再释放 Horizon 与 Shadow Progress 等变量。不同方法要同时报告相同最大状态预算下的结果、实际计算预算与实测耗时，不通过限制强基线的合法能力制造优势。

负载：静态 Batch B=1/4/16/32（显存允许后扩展），在线 Poisson、Bursty 与长短混合上下文。先测各基线的饱和吞吐，再选择从轻载到接近饱和的公共到达率，并测试突发后恢复。固定到达 Trace 和 Prompt/生成配置。采用多次重复和按请求/来源统计不确定性。

## 7. 核心指标和 Go/No-Go

| 指标 | 含义 |
|---|---|
| Committed Tokens/s、Goodput | 真正的端到端 Serving 收益，Goodput 需明确 SLO |
| TTFT、TPOT、P50/P95/P99 | 延迟与公平性，确认吞吐提升不是靠拖延请求 |
| Token-loop Work / Output Token | 总计算投入，包括被拒绝分支 |
| Wasted / Reused Loop Work | 最终失效 / 可沿正确路径复用的计算 |
| Path Survival、Correct-path Coverage | 区分路径可靠性与单位置覆盖 |
| Launch Lead、Restart Delay | 衡量延后扩张和备用分支的真实代价 |
| Readout Count / Time | 防止过频 LM Head/Coda 抵消收益 |
| KV Bytes、Row Occupancy、Peak Memory | 物理执行与缓存成本 |

Go/No-Go：

1. 如果更深窄树只改善覆盖率、却不改善实际成本—收益曲线，停止把 Depth–Breadth 作为主线。
2. 如果真实投机轨迹上的风险特征失去区分度，或者祖先风险无法被可靠估计，先退回简单的固定策略。
3. 如果 B6 不能超过调优后的固定策略与 B3/B4/B5，说明联合深度宽度决策没有独立价值。
4. 如果 B7 相较于 B6 没有稳定的动态负载收益，不能声称 Global Forest 是必要贡献。
5. 只有确认最终输出正确、端到端吞吐有可重复提升、尾延迟没有不可接受恶化，才进入 SGLang 深度集成与 Kernel 优化阶段。

不预先虚构加速比或通过 AUROC、理论覆盖率替代系统结果。

## 8. 与相关工作的关系及 Novelty 边界

以下为此前讨论中采用的技术定位，而非本报告新完成的论文复现。

| 相关工作 | 已有机制 | 本方向需证明的额外价值 |
|---|---|---|
| [WaveFront](https://arxiv.org/abs/2609.23033) | 单路径跨深度流水线 | 根据状态改变何时启动和扩张后缀 |
| [LoopSpec](https://arxiv.org/abs/2609.17184) | 深层备用 Proposal 与 Gating | 深度、宽度、跨请求资源机会成本的联合决策 |
| [LoopFill](https://arxiv.org/abs/2611.19649) | 多来源候选树、路径评分和 Top-N | 不仅对已有树排序，而是决定提前扩张是否值得 |
| [LoopAhead](https://arxiv.org/abs/2610.21594) | 中间反馈、节点暂停和恢复 | 证明动态资源投资优于现有反馈机制 |
| [LoopSkim](https://arxiv.org/abs/2611.19896) | 多深度检查与纠错 | 分离检查频率收益，避免重复已有机制 |
| [LoopCache](https://arxiv.org/abs/2611.24301) | 动态 Draft 更新及 KV 调度 | 处理不同预算下的精确状态与物理成本 |
| [PackLoop](https://arxiv.org/abs/2611.30205) | Row Packing 和并发感知执行 | 将局部候选价值与多个请求的 GPU 边际成本结合 |
| [EAGLE-2](https://arxiv.org/abs/2406.16858) | 上下文相关的置信度驱动动态树 | 利用 Loop 自身深度可调及 Draft/Verify 共享执行特性 |

仅凭“低 Margin 则增加 Top-K”“多检查点”“暂停低分支”或“全局 Top-N”不能构成明确的新贡献。潜在贡献应来自 **Loop 深度和投机宽度的可替代关系、祖先级风险对后代计算价值的影响、动态负载下联合选择动作的实际系统收益**。是否具备论文级 Novelty 尚待强基线和进一步文献对照确认。

## 9. 当前局限与下一步决策

当前报告只有 18 个来源、9 个独立确认来源，Huginn 原生 AR 仅 24 位，且以 FP32 诊断为主。低错误率深度的拒绝样本非常少（如 Huginn R24 仅 8 次）；真实高并发 BF16 Serving 的规律与收益均未验证。报告没有证明深度变化导致的置信度差异可直接解释 GPU 性能，也没有提供所有反事实动作的执行代价。

**下一步优先做 P0 和 P1。** 在统一 Runtime 中验证一条单路径、一个备用分支、一次延后 Readout 三种动作是否有稳定且互补的收益，再决定是否值得加入复杂的跨请求 Forest Scheduler。第一轮无需训练新 Drafter、无需复杂风险网络、无需额外设计 KV Kernel。

## 附：资料来源与口径

- `loop_rejection_report.html`（2026-12-03）：跨模型共同结论、逐深度诊断、实验口径，以及内嵌 `DATA` 中的 `subsets.confirmation_tf.depths`、`entropy_regime_breakdown`、`entropy_hist_conf_tf`、`multivariate`、`no_lm_head`、`traj_summary`。本文覆盖率与低熵计数来自这些数据，未重新运行原始 GPU 实验。
- `Loop_Global_Speculation_Forest.md`（2026-12-03）：此前跨请求联合调度设计，尤其是计算投资、沉没成本、GPU Row 边际成本和统一 Runtime 的研究设定。
- 第 3–8 节的算法、目标函数、消融实验和验收标准是根据上述材料形成的后续研究规划，并非原报告已证实的结果；相关论文定位沿用此前分析。
