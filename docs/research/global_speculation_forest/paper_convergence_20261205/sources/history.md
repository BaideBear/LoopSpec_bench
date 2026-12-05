# 分支 · Loop投机解码分类总结

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>我们已经分析过很多的Loop Transformers+投机解码的论文，分类总结一下</strong></p></td></tr></tbody></table>

# Loop Transformers + Speculative Decoding：研究工作分类总结

结合我们过去几轮对 LoopSpec、CopyLoop、WaveFront、LoopAhead、LoopFill、LoopSkim、LoopCache、DAS、PackLoop 等工作的分析，我认为不能简单地把它们都归类为 Speculative Decoding 算法。

它们实际上在解决不同层次的问题：

1. **候选生成（Draft Generation）**：如何利用 Loop Transformer 的中间计算状态，低成本地预测未来 Token？
2. **候选组织（Candidate Organization）**：如何把不同来源、不同长度的候选组织成 Tree 或其他结构？
3. **执行流水线（Execution Pipeline）**：如何安排不同 Token、不同 Loop 深度的计算，使共享参数得到更充分的利用？
4. **验证与提交（Verification & Commit）**：如何尽早发现错误，控制回滚成本，并保证采样正确性？
5. **KV 与状态管理（KV/State Management）**：不同 Loop 深度的 KV 如何复用、更新和保存？
6. **Serving 调度（Serving & Scheduling）**：如何把单请求投机扩展成多请求的整体优化问题？

这六个维度是相互关联的，但并不等价。例如，一个工作可能提出了很好的 Draft 算法，却没有解决高并发下的资源竞争；另一个工作可能没有提出新的候选生成算法，却通过改变 GPU 执行组织获得加速。

下面按照这些技术维度及其代表工作梳理。

## 一、第一类：基于 Loop 中间状态的自投机与流水线

这类工作的共同出发点是：

**Loop Transformer 的每个中间循环都能产生下一 Token 的预测，因此不必等待一个 Token 完成全部 Loop，才开始计算下一个 Token。**

它们主要研究如何利用不同 Loop 深度的预测，形成流水线。

### 1. LoopSpec：最基础的浅层自投机

**<Entity value="LoopSpec" category="other" disambig="Pipelined Self-Speculative Decoding for Looped Transformers"/>**
<badge color="success">Training-free</badge>

arXiv:2609.17184 · 2026

核心：Intermediate Loop Readout + Self-Speculation

**基本机制：**

- 在浅层 Loop \(d_1\) 取得当前 Token 的预测，立即把这个预测作为下一个 Token 的输入。
- 当前 Token 继续向更深 Loop 推进，下一个 Token 也开始计算。
- 如果浅层预测被接受，下一个 Token 已经提前完成了一部分计算。
- 如果预测错误，则丢弃依赖错误 Token 的计算，回到正确前缀重新执行。

它还设计了一个重要机制：**Residual Second Proposal**。

例如：
- Loop 1 预测 A，启动 A 对应的后续计算。
- Loop 2 发现 A 不可靠时，产生第二候选 B。
- 如果 A 最终被拒绝，可以尝试保留 B 对应的计算进度。

第二条候选路径通过 Gating 机制按需启动，避免无条件增加计算。

论文还推导了第一、第二候选深度的理论最优选择。报告最高 6.83× 的加速。[LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2609.17184)

**它解决的问题：** 如何不训练额外 Draft Model，直接利用 Loop 内部的预测完成自投机。

**局限：** 后续 Token 的启动仍然受到前一个 Token 到达 Draft Depth 的限制；错误分支也可能继续执行较长时间。

### 2. WaveFront：将投机与验证融合为对角线流水线

**<Entity value="WaveFront Decoding" category="other" disambig="Parallelized Self-Speculative Decoding for Looped Language Models"/>**
<badge color="success">Training-free</badge>

arXiv:2609.23033 · 2026

核心：Diagonal Wavefront Scheduling

WaveFront 的关键改进不是提出新的 Draft 来源，而是改变执行方式。

它把不同 Token Position、不同 Loop 深度的计算放进同一次共享参数执行中。

假设模型有四个 Loop：

**概念上的流水线**

横向为循环深度，纵向为 Token Position

<table columnSizing="equal">
<table-row>
<table-cell width="24%">
Position
</table-cell>
<table-cell>
L1
</table-cell>
<table-cell>
L2
</table-cell>
<table-cell>
L3
</table-cell>
<table-cell>
L4
</table-cell>
</table-row>
{#each [{p:"Token 1",v:["完成","推进","推进","验证"]},{p:"Token 2",v:["Draft","推进","推进","等待"]},{p:"Token 3",v:["Draft","推进","等待","等待"]},{p:"Token 4",v:["Draft","等待","等待","等待"]}] as r}
<table-row>
<table-cell>
{r.p}
</table-cell>
{#each r.v as v}
<table-cell>

{v}

</table-cell>
{/each}
</table-row>
{/each}
</table>

*示意图：不同位置同时处于不同的循环深度。实际调度由 WaveFront 的对角线推进规则决定。*

其核心调度分为三个逻辑部分：

- P：接收新的 Token Position。
- R：将所有正在运行的位置向前推进一个 Loop。
- C：产生 Readout，处理 Draft 和 Full-depth Commit。

每轮中：
1. 新位置从浅层开始计算。
2. 旧位置继续向更深层推进。
3. 到达 Draft Depth 的位置产生新候选。
4. 到达 Full Depth 的位置完成验证。
5. 一旦发现错误，后方依赖位置被 Flush。

它的核心价值是取消传统 Draft-then-Verify 的阶段边界，让 Draft 和 Verify 在同一条流水线里并行进行。[WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2609.23033)

**与 LoopSpec 的区别：**

| 对比 | LoopSpec | WaveFront |
|---|---|---|
| 主要贡献 | 浅层自投机、双候选 | 对角线流水线 |
| 执行方式 | 投机分支推进 | 所有活跃位置持续推进 |
| 核心目标 | 减少串行 Loop | 消除 Draft/Verify 阶段隔离 |
| 主要问题 | 候选启动依赖 | KV 流量与不同深度的执行布局 |

WaveFront 还研究了 Cross-Recurrence KV Sharing，以缓解不同 Loop 的 KV 访问开销。

**我的理解：** LoopSpec 确立了 Loop 自投机的基本机制，WaveFront 则把它提升为一种持续的执行调度方式。

---

## 二、第二类：扩展 Draft 来源与多 Token 候选树

这类工作不再满足于仅仅使用浅层 Loop 的 Top-1 预测。

它们试图解决一个问题：

**如何在一个 Token 尚未完成全部 Loop 时，就提前获得更多未来 Token 的候选？**

### 3. CopyLoop：基于上下文复制的多 Token 投机

**<Entity value="CopyLoop" category="other" disambig="Fast Looped Transformer Decoding via Context Copying and Shallow Screening"/>**
<badge color="success">Training-free</badge>

arXiv:2610.38822 · 2026

核心：Context Copying + Shallow Screening

CopyLoop 的出发点是：很多生成任务，特别是代码生成和长推理，存在大量可复用的上下文片段。

因此它不必完全依赖模型预测未来 Token。

主要过程：

1. 在已有上下文中寻找匹配的历史 Suffix。
2. 复制该 Suffix 后面的一段 Token，作为多 Token Draft。
3. 利用浅层 Loop 对复制的候选进行 Screening。
4. 错误分支尽早被淘汰，正确分支继续向 Full Depth 推进。
5. 新的 Block 可以在旧 Block 尚未完成 Full-depth Verification 时启动。

它的关键在于将 Context Copy 与 Continuous Recurrent Scheduling 结合，而不是简单地做 Prompt Lookup。

论文报告 Base 模型上约 2.98–10.70× 的加速，Thinking 模型上约 2.74–3.52×。[CopyLoop: Fast Looped Transformer Decoding via Context Copying and Shallow Screening](https://arxiv.org/abs/2610.38822), [LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.org/abs/2610.21594)

**核心特点：** Draft 来自上下文，不需要训练额外的预测模型。

**局限：** 依赖上下文中的可复用片段；候选本身可能较长，但仍需要付出错误分支的计算代价。

### 4. LoopAhead：训练式 Lookahead Drafter

**<Entity value="LoopAhead" category="other" disambig="Speculating Ahead for Faster Decoding in Looped Language Models"/>**
<badge color="info">Learned Drafter</badge>

arXiv:2610.21594 · 2026

核心：LAD + Feedback-Guided Scheduling

LoopAhead 与前面的工作有一个本质区别：

它专门训练了一个轻量级的 Lookahead Drafter（LAD）。

LAD 接收：
- 多个早期 Loop 的 Hidden States。
- 当前浅层预测产生的 Native Anchor。

然后一次预测多个未来 Token。

**Early Loop Hidden States + Native Anchor**

<icon name="arrow-down" color="secondary" size="lg"/>

**Lookahead Drafter (LAD)**

一次产生多个未来 Token 候选

<icon name="arrow-down" color="secondary" size="lg"/>

**Candidate Branches**

<badge color="success">Branch A</badge>
<badge color="warning">Branch B</badge>
<badge color="success">Branch C</badge>

<icon name="arrow-down" color="secondary" size="lg"/>

**Intermediate Loop Feedback**

Keep / Pause / Resume

<icon name="arrow-down" color="secondary" size="lg"/>

**Full-depth Verification**

决定最终输出与提交

另一个关键贡献是 Feedback-Guided Scheduling。

例如：
- 某个候选分支与中间 Loop 的预测冲突，就暂停该分支。
- 暂停时保留已经完成的 KV/状态。
- 后续有机会时可以 Resume。
- 最终仍由 Full-depth Target 决定接受与否。

因此，它并不只是提高 Draft Accuracy，而是把中间深度的预测用于控制分支的执行资源。

论文报告最高 7.82× 加速。[LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.org/abs/2610.21594)

**优点：** 提前生成多个未来 Token，同时能提前停止没有希望的分支。

**代价：** 需要训练 Drafter，并且引入额外参数、显存和调度逻辑。

### 5. LoopFill：将多种 Draft 来源统一到一棵 Tree

**<Entity value="LoopFill" category="other" disambig="Pipelined Multi-Token Speculative Decoding for Looped Transformers"/>**
<badge color="success">Training-free</badge>

arXiv:2611.19649 · 2026

这是我们最近重点分析过的工作之一。

它的主要创新不是发明一个新的 Drafter，而是：

**把模型自己的浅层预测和上下文检索得到的多 Token 候选，统一组织到一棵 Draft Tree 中。**

它有两种候选来源：

- Local Suffix Tree：当前请求的 Prompt 和已经生成的历史。
- Global Suffix Tree：已经完成的其他请求的输出。
- Shallow Loop Prediction：模型在指定浅层产生 Top-K 候选。

其中 Local/Global Suffix Tree 都属于上下文检索来源，不是跨请求共享 KV。

例如：

**统一 Draft Tree 示意**

Relative throughput: 46%
**Root**

I would like

<icon name="arrow-down" color="secondary"/>
<grid columns={2} gap={2}>
<grid-item>

**to**

*Shallow Draft*

<icon name="arrow-down" color="secondary"/>

**join**

*Suffix Retrieval*

<icon name="arrow-down" color="secondary"/>

**Lean**

</grid-item>
<grid-item>

**coffee**

*Suffix Retrieval*

<icon name="arrow-down" color="secondary"/>

**shop**

</grid-item>
</grid>

*概念示意：浅层模型预测可以成为检索新 Suffix 的前缀，检索结果也可以反过来扩展浅层预测。*

它的几个重要设计：

1. 两种 Drafter 可以在同一个 Tree 上添加节点。
2. 相同父节点下的相同 Token 合并为一个节点，避免重复计算。
3. 每个节点具有独立的 Loop 计算进度。
4. 根据路径分数进行排序，选择 Top-N 节点进入下一轮执行。
5. Root 达到 Full Depth 后，决定真正输出的 Token。
6. 如果某个子节点匹配最终输出，就将其提升为新的 Root，保留已经完成的 Loop 和后代节点。

其路径分数综合了浅层模型预测概率和 Suffix 出现频率。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.org/html/2611.19649)

**LoopFill 的重要局限：**

它为每个 Request 独立维护 Draft Tree，虽然将不同请求、不同 Loop 深度的节点放进共享 Batch 执行，但其 Top-N 预算仍然主要是 per-request 的。

论文的实验也揭示了一个很重要的问题：

Huginn-3.5B 上，Batch Size 为 16 时，Draft Node Budget 从 16 增大到 64，端到端吞吐下降 43%。

这说明：增加候选数量，并不意味着增加 Serving 吞吐。投机计算本身也会争抢 GPU 资源。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.org/html/2611.19649)

---

## 三、第三类：把中间 Loop 变成多级验证器

### 6. LoopSkim：Multi-Depth Verification

**<Entity value="LoopSkim" category="other" disambig="Lossless Multi-Depth Speculative Decoding for Looped Language Models"/>**
<badge color="success">Training-free</badge>

arXiv:2611.19896 · 2026

LoopSkim 是我们讨论 Fixed Gumbel Draws 时重点分析的工作。

它的核心观察很直接：

**一个 Draft Token 从浅层进入流水线之后，本来就要经过后续所有 Loop。为什么不让每一个 Loop 都承担一次验证任务？**

传统思路是：

```text
Context Copy
     ↓
Shallow Draft
     ↓
Intermediate Loops：继续计算
     ↓
Full-depth Verify
     ↓
Commit / Rollback
```

LoopSkim 则变成：

```text
Context Copy
     ↓
Admission Check
     ↓
Loop 2 Check
     ↓
Loop 3 Check
     ↓
Loop 4 Check
     ↓
Full-depth Commit
```

每次中间检查都可以：
- 发现第一个错误 Token。
- 用当前深度的 Readout 替换它。
- 丢弃依赖错误 Token 的后续位置。
- 让后面的计算尽早停止，而不是等到最后一个 Loop 才发现错误。

候选主要来自 N-gram Context Copy，也可以额外添加一个训练好的 Draft Head。[LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/html/2611.19896)

#### Fixed Gumbel Draws：它为什么能够保证 Sampling 无损？

这是 LoopSkim 最值得单独理解的技术。

普通 Sampling 中，不同 Loop 深度的概率分布不同。如果每个深度独立随机采样，那么即使两个分布非常接近，抽出的 Token 也可能不同。

这样就无法直接通过 Token 相等来判断候选是否正确。

LoopSkim 使用了一个 Coupled Sampling 思路。

对每一个输出位置 \(i\) 和词表 Token \(v\)，提前固定一个 Gumbel 随机数：

\[
g_{s,i,v}\sim \operatorname{Gumbel}(0,1)
\]

所有 Loop 深度在这个位置上使用同一组随机数：

\[
\hat{x}^{(r)}_i =
\arg\max_v
\left[
\log p_r(v\mid x_{<i})+g_{s,i,v}
\right]
\]

这样：

- Loop 1 有自己的概率分布，但使用固定的 Gumbel。
- Loop 2 使用自己的概率分布，但仍使用同一组 Gumbel。
- Full-depth 使用最终概率分布，也使用同一组 Gumbel。

**为什么无损？**

1. Gumbel-Max 保证 Full-depth 的最终采样仍然服从目标模型的概率分布。
2. 对于同一个位置，所有深度的采样都由相同随机数耦合。
3. 中间深度只决定是否继续执行、是否替换 Draft，不决定最终提交。
4. 只有 Full-depth 的 Readout 可以提交 Token。

因此，中间层即使提前替换了错误候选，也不会改变 Full-depth 对应的最终采样结果。

论文在精确算术下证明：无论存在多少次中间检查、多少条 Draft Chain，最终输出都与使用同一随机数的普通 AR 采样一致。[LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/html/2611.19896)

注意：这是 LoopSkim 的采样耦合机制，不是一个独立的 Loop Speculative Decoding 算法。

**LoopSkim 与 CopyLoop 的区别：**

| | CopyLoop | LoopSkim |
|---|---|---|
| Draft | Context Copy | Context Copy |
| 早期检查 | Shallow Screening | Admission Check |
| 中间 Loop | 继续推进 | 每个指定深度都能验证 |
| 错误处理 | 提前筛除 | 多级替换和回滚 |
| Sampling | 不是其主要贡献 | Fixed Gumbel 无损采样 |

LoopSkim 报告不训练版本相对 LoopSpec 平均 1.73× 的加速倍率；增加 Draft Head 后，这个倍率达到 1.99×。[LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/html/2611.19896)

---

## 四、第四类：从 KV 和 Prefix 信息质量入手

前面几类工作主要是在思考如何产生候选、如何调度候选。

但这里出现了另一个重要问题：

**浅层 Loop 的预测质量，除了取决于自身计算深度，还取决于它读取的 Prefix KV 处于什么深度。**

### 7. DAS / DAS-Wave：Depth-Asynchronous Self-Speculation

**<Entity value="DAS" category="other" disambig="Depth-Asynchronous Self-Speculation for Looped Transformers"/>**
<badge color="info">KV/Representation</badge>

arXiv:2609.34538 · 2026

它的核心发现：

在 Loop Transformer 中，Q、K、V 的表示并不是以相同速度收敛到最终深度。

论文观察到：
- Q、K 往往较早接近最终表示。
- V 的变化相对更大。
- 使用成熟的 Prefix V，可以明显改善浅层 Draft 的预测效果。

因此 DAS 提出了 Mature-V：

**传统 Depth-Aligned Attention**
<grid columns={2} gap={2}>
<grid-item>

**Shallow Q/K**

</grid-item>
<grid-item>

**Shallow Prefix V**

</grid-item>
</grid>

---

**DAS：Mature-V**
<grid columns={2} gap={2}>
<grid-item>

**Shallow Q/K**

</grid-item>
<grid-item>

**Full-depth Prefix V**

</grid-item>
</grid>

*浅层 Draft 计算可以读取已经验证完成的 Prefix 的成熟 V，而不必让自身继续执行更深的 Loop。*

也就是说，Draft 的计算深度与 Prefix 信息的深度可以解耦。

进一步的 DAS-Wave：
- 利用 carried parallel refinement 同时推进多个候选位置。
- 在多轮 refinement 中保留中间状态。
- 逐渐扩大候选 Block。
- 最后通过独立的 Full-depth Verifier 确认。

它报告平均吞吐加速 4.00–6.96×。[Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers](https://arxiv.org/abs/2609.34538)

**这类工作的核心价值：** 不只是让 Draft 更早出现，而是提高浅层 Draft 能够使用的信息质量。

### 8. LoopCache：动态 Draft 更新 + Cyclic KV Cache

**<Entity value="LoopCache" category="other" disambig="Accelerating Long-Context Self-Speculative Decoding for Looped Transformers"/>**
<badge color="info">KV/Memory</badge>

arXiv:2611.24301 · 2026

LoopCache 主要针对 WaveFront 和 LoopSpec 的两个问题：

1. Draft 只在固定 Loop 深度产生，忽略中间深度的预测变化。
2. 不同 Loop 的 Token 同时执行时，需要读取不同 Loop 的 KV Cache，导致长上下文 KV 流量增大。

它提出两项设计。

**第一：Confidence-Guided Dynamic Draft Updating**

不再固定一个浅层 Draft 一直运行。

随着 Token 经过更多 Loop：
- 观察中间深度的预测。
- 根据预测置信度和预测切换情况更新 Draft。
- 尽早纠正过时的预测。
- 避免后续 Token 长时间建立在错误轨迹上。

**第二：Cyclic Loop KV Cache**

假设有 \(R\) 个 Loop，每个 Loop 原本都有独立 KV Cache。

LoopCache 采用循环式的 KV 访问安排：

- 全局 Step 按固定周期访问不同 Loop 的 KV。
- 每个 Step 限制为访问一个 Loop 对应的 KV Cache。
- 如果某个 Token 尚未处于对应 KV 的执行周期，就等待最近一次匹配的周期进行精确验证。
- 对少数 KV 跨 Loop 变化特别明显的浅层，选择性保留独立 KV Cache。

这不是简单地把所有 Loop 的 KV 合并，而是通过执行时序重新组织 KV 的访问。[LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2611.24301)

论文报告相对 WaveFront 和 LoopSpec 分别达到平均 10.25× 和 14.56× 的加速倍率。[LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2611.24301)

**与 DAS 的区别：**

- DAS：解决浅层 Draft 读取什么深度的 Prefix 信息。
- LoopCache：解决 Draft 如何随着深度更新，以及不同 Loop 的 KV 如何安排访问。

两者都在利用 Loop 深度，但优化对象完全不同。

---

## 五、第五类：面向高并发 Serving 的执行布局优化

### 9. PackLoop：Row-Packed Self-Speculation

**<Entity value="PackLoop" category="other" disambig="Row-Packed Self-Speculative Decoding for Looped Language Models under Concurrency"/>**
<badge color="success">Concurrency-aware</badge>

arXiv:2611.30205 · 2026

这是我们 11 月 29 日刚刚详细分析的工作。

它和前面工作的出发点有明显区别。

前面的工作主要优化单个请求内部的投机流水线。

PackLoop 关注：

**当 GPU 上有很多并发请求时，投机计算的布局是否仍然合理？**

它提出一个非常重要的观察：

在高并发情况下，执行成本的关键单位是 KV Row。

一个 Row 对应：

\[
\text{Request}\times\text{Loop}
\]

即某个 Request 在某个 Loop 上推进时，需要读取一次该 Loop 对应的 KV Cache。

同一个 Row 中增加多个 Token Position，可能只需要一次 KV 读取，而不是为每个 Position 单独读取 KV。

这里需要特别纠正一个容易产生的误解：

**PackLoop 不是把多个 Request 合并到同一个 KV Row。它是在同一个 Request、同一个 Loop 的 Row 中积累更多 Token Position。** 不同请求仍然有各自的 KV 状态和 Row。[PackLoop: Row-Packed Self-Speculative Decodingfor Looped Language Models under Concurrency](https://arxiv.org/html/2611.30205)

#### PackLoop 如何执行？

它有两种候选来源：

1. Loop 1 的 Readout 产生的自投机 Token。
2. Context Copy：在历史上下文中寻找当前 1–4 Token Suffix 的最近匹配，复制后续最多 8 个 Token。

这两类候选的放置方式非常重要：

- Loop 1 的自投机和 Context Copy 都进入本来就要读取的 Loop 1 Row。
- Loop 1 对 Context Copy 的候选进行 Screening。
- 通过的 Token 进入更深 Loop。
- 深层 Loop 不再每次只推进一个位置，而是积累多个 Ready Position，一起执行。

**PackLoop 的深层流水线示意**

一个请求内部，多个 Position 在同一个 Loop Row 中批量推进

<badge color="info">Loop 1</badge>
{#each ["P1","P2","P3","P4"] as p}

{p}

{/each}

<badge color="success">Loop 2</badge>

等待

{#each ["P1","P2","P3","P4"] as p}

{p}

{/each}

<badge color="success">Loop 3</badge>

等待

等待

{#each ["P1","P2","P3","P4"] as p}

{p}

{/each}

*概念示意：深层 Loop 的多个位置以 Block 形式推进，各阶段之间错开一轮，形成流水线。*

默认深层 Block 最大宽度 \(Q=8\)。

#### EOQ Admission：什么时候应该等待？

这是 PackLoop 很值得关注的调度设计。

它借鉴库存管理中的 Economic Order Quantity（EOQ），决定深层 Loop 应该积累多少 Ready Cells 再推进。

其核心公式为：

\[
B^*=\sqrt{\frac{2a\rho}{\kappa}}
\]

其中：
- \(a\)：Ready Cell 的到达速率。
- \(\rho\)：执行一行 KV 读取的成本相对于平均 Pass 时间的比例。
- \(\kappa\)：Cell 隐藏着错误预测、可能导致后续计算浪费的概率。

直观上：

- KV Row 读取越贵，越值得等待更多位置一起执行。
- 错误预测的风险越大，越不应该等待太久。
- 低负载下，等待阈值很低，行为接近 WaveFront。
- 高负载或长上下文下，等待阈值增大，深层 Loop 形成 Block。

因此，它实际上形成了一个可以在 Wavefront 与 Block Execution 之间动态变化的执行方式。[PackLoop: Row-Packed Self-Speculative Decodingfor Looped Language Models under Concurrency](https://arxiv.org/html/2611.30205)

实验结果

在 164 个负载点上，PackLoop 使用一个配置，在 161 个点上超过了逐点选择最佳配置的已有调度，报告中位加速 1.25×，最高 1.76×，且没有显著变慢。实验覆盖 1–192 个并发请求和最长 32K 上下文。[PackLoop: Row-Packed Self-Speculative Decodingfor Looped Language Models under Concurrency](https://arxiv.org/html/2611.30205)

**我对 PackLoop 的定位：** 它不是在提出一个更强的 Draft 算法，而是在重新思考高并发情况下应该怎样组织已有的 Speculative Work。

这也是它和 WaveFront 最大的差异。

---

---

## 六、把所有工作放在一张技术地图中

前面九项工作其实可以按照三个问题重新组织。

### 1. Draft 从哪里来？

| Draft 来源 | 代表工作 | 核心机制 |
|---|---|---|
| 浅层 Loop Readout | LoopSpec、WaveFront | 利用中间深度预测 |
| 历史上下文 | CopyLoop、LoopSkim | Suffix / N-gram Copy |
| 模型训练的 Drafter | LoopAhead | LAD 多 Token 预测 |
| 多来源融合 | LoopFill | Shallow Prediction + Suffix Tree |
| 动态深度更新 | LoopCache | 利用中间 Loop 修正 Draft |
| 已有计算状态 | DAS-Wave | 深度异步 Prefix 信息 |

### 2. 如何组织候选和执行？

| 执行方式 | 代表工作 | 核心机制 |
|---|---|---|
| 双候选流水线 | LoopSpec | 浅层 Proposal + 深层备用 Proposal |
| 对角线流水线 | WaveFront | 不同 Token、不同 Loop 深度合批 |
| 连续筛选流水线 | CopyLoop | Shallow Screening |
| 多分支暂停与恢复 | LoopAhead | Feedback-Guided Scheduling |
| 多来源 Draft Tree | LoopFill | 统一候选树、Top-N 剪枝 |
| 多级验证流水线 | LoopSkim | 每个中间深度都可以检查 |
| Row-Packed Block | PackLoop | 同一 Request×Loop 积累多个位置 |

### 3. 如何处理正确性与 KV？

| 问题 | 代表工作 | 解决思路 |
|---|---|---|
| 浅层预测不可靠 | LoopSpec | 深层备用候选 |
| 错误发现太晚 | LoopSkim | 中间深度提前替换 |
| Sampling 无损 | LoopSkim | Fixed Gumbel Draws |
| Prefix 信息不够成熟 | DAS | Mature-V |
| KV 访问过多 | LoopCache | Cyclic Loop KV |
| 高并发下 Row 利用率低 | PackLoop | Row Packing + EOQ |

这里还需要区分三个容易混淆的概念：

- **Cross-Recurrence KV Sharing**：不同 Loop 之间共享 KV 信息。
- **Cyclic Loop KV Cache**：按周期安排不同 Loop KV 的访问。
- **Row Packing**：同一个 Request、同一个 Loop 中批量推进多个 Token Position。

它们优化的是不同层次的问题。

---

## 七、这些工作之间的演进关系

我认为这批论文可以整理成下面这条技术演进路线：

1. **第一阶段：利用 Loop 中间预测**

LoopSpec → WaveFront

从浅层自投机发展到连续的混合深度流水线。

2. **第二阶段：扩大 Draft 的来源和长度**

CopyLoop → LoopAhead → LoopFill

从单 Token 预测扩展到上下文复制、训练式多 Token 预测和多来源候选树。

3. **第三阶段：提高验证效率和正确性**

LoopSkim → Fixed Gumbel Draws

从最终深度验证扩展到多深度提前检查，同时解决 Sampling 无损问题。

4. **第四阶段：优化信息与内存访问**

DAS → LoopCache

开始考虑不同深度的 Prefix 信息质量，以及 Loop-specific KV 的访问和管理。

5. **第五阶段：面向高并发的执行布局**

PackLoop

不再只考虑单个请求能够提前生成多少 Token，而是考虑高负载下如何降低每个 Token 带来的额外执行成本。

需要注意：这些论文报告的加速数字不能直接横向排名。模型、GPU、上下文长度、Batch Size、吞吐和延迟指标均有差异。

---

## 八、与传统 AR Speculative Decoding 的联系

我们之前还专门讨论过：传统 AR Speculative Decoding 中，有哪些思想可以迁移到 Loop Transformer？

我把它们分成四类。

| 传统 AR 工作/思路 | 可以迁移的内容 | Loop 特有的改造 |
|---|---|---|
| REST / Prompt Lookup | 上下文检索产生 Draft | 在不同 Loop 深度进行筛选 |
| Medusa / Hydra | 多分支候选树 | 节点拥有独立 Loop 进度 |
| EAGLE / EAGLE-2 | Hidden State Draft、动态 Tree | 结合不同深度的 Hidden State |
| SpecInfer / 多 Draft Tree | 多来源候选统一组织 | 处理不同请求的 KV 和循环状态 |
| Sequoia | 硬件感知 Tree 剪枝 | 计算 Loop 深度和 KV Row 成本 |

这里有一个重要区别：

普通 AR 的候选树主要考虑 Token 的概率、分支宽度和验证成本。

Loop Transformer 还多出了一个维度：

**一个候选节点已经完成了多少次 Loop 计算，以及它当前持有哪一份 Loop-specific KV 状态。**

因此，不能简单地把 AR 的 Tree Pruning 算法搬过来。

---

## 九、对我们自己的研究方向意味着什么？

结合我们最近讨论的研究构想：

> 每个 Request 独立维护自己的 Draft Tree，但整个 Batch 作为一个统一优化对象，对所有 Request 的 Tree 进行联合剪枝和调度。

我认为这是一个值得继续研究的方向，而且它与现有论文之间存在比较明确的区别。

### 1. 现有工作分别解决了什么？

| 工作 | 已经解决的部分 | 尚未解决的部分 |
|---|---|---|
| LoopSpec | 单请求自投机流水线 | 多请求联合候选优化 |
| WaveFront | 跨深度执行合批 | 多请求 Tree 联合调度 |
| CopyLoop | 上下文候选生成 | 全局候选资源分配 |
| LoopAhead | 动态分支暂停和恢复 | Batch 级联合决策 |
| LoopFill | 单请求多来源 Tree | 跨请求全局剪枝 |
| LoopSkim | 多深度提前验证 | 全局候选资源调度 |
| DAS | Prefix 信息深度解耦 | 多请求联合调度 |
| LoopCache | Draft 更新与 KV 管理 | 多请求联合优化 |
| PackLoop | 高并发 Row 布局 | 多请求 Tree 级联合剪枝 |

尤其值得注意：

- LoopFill 已经将多个来源的 Draft 合并到一棵 Tree，但主要是每请求独立维护和剪枝。
- LoopAhead 已经有分支级动态调度，但不是全局 Batch Tree 优化。
- PackLoop 已经引入负载感知的全局执行成本模型，但它优化的是 Row 和 Block，而不是多个 Request 的候选树。

因此，我们不能仅仅说自己要做 Multi-Request Speculative Decoding。需要把贡献落到更明确的优化问题上。

### 2. 我认为真正值得探索的是 Global Speculation Forest

**逻辑层：每个 Request 保持独立的 Tree**
<grid columns={3} gap={2}>
<grid-item>

**Request A**
<badge color="info">Tree A</badge>

独立 Prefix / KV

</grid-item>
<grid-item>

**Request B**
<badge color="info">Tree B</badge>

独立 Prefix / KV

</grid-item>
<grid-item>

**Request C**
<badge color="info">Tree C</badge>

独立 Prefix / KV

</grid-item>
</grid>

<icon name="arrow-down" color="secondary" size="lg"/>

**Global Speculation Forest**

统一评估所有请求的候选节点、计算进度和资源需求

---

- Tree Topology：保留哪些分支？
- Recurrent Progress：哪些节点值得继续推进？
- KV Cohort：哪些节点可以共同执行？
- Execution Cost：占用多少 Row、KV 读取和 GEMM 资源？

<icon name="arrow-down" color="secondary" size="lg"/>

**Global Scheduler**

全局预算分配、节点剪枝、执行批次组织

<icon name="arrow-down" color="secondary" size="lg"/>

**GPU Execution**

按兼容的执行状态进行物理合批

这里必须强调：

逻辑上可以把所有请求的候选组织成一个 Forest，但不能因为两个请求产生了相同 Token，就直接合并它们的 KV 或计算状态。

真正应该联合优化的是：

1. 哪些 Request 的哪些候选值得继续计算？
2. 哪些候选虽然预测概率较高，但由于 KV 状态不匹配，执行代价过大？
3. 哪些候选可以与其他请求的工作一起组成高效 GPU Batch？
4. 如何根据当前负载动态分配 Speculation Budget？
5. 一个候选被拒绝时，如何尽可能保留其他分支的有效计算？

**我认为最值得深入的 Novelty 是：把 Speculation Tree Pruning 从单请求问题提升为考虑 Recurrent Progress 和 KV Layout 的 Batch-Level Scheduling 问题。**

这样既能继承 LoopFill 的多来源候选、LoopAhead 的动态分支调度，也能结合 PackLoop 的真实执行成本模型，而不是重复设计一种新的 Draft 算法。

---

## 十、最终总结：我们应该记住哪些工作？

如果要形成一份长期使用的研究参考，我建议这样记忆：

<badge color="info">基础流水线</badge>
**LoopSpec、WaveFront**

解决 Loop 中间状态如何变成流水线。

---

<badge color="info">候选生成</badge>
**CopyLoop、LoopAhead、LoopFill**

解决未来 Token 从哪里来，以及如何形成多分支 Tree。

---

<badge color="info">验证正确性</badge>
**LoopSkim、Fixed Gumbel Draws**

解决如何利用中间 Loop 提前验证，以及 Sampling 如何保持无损。

---

<badge color="info">KV 与内存</badge>
**DAS、LoopCache**

解决浅层计算的信息质量与 Loop-specific KV 访问问题。

---

<badge color="success">Serving 调度</badge>
**PackLoop**

解决高并发下如何组织投机计算，降低 Row 级执行成本。

我的总体判断是：**Loop Speculative Decoding 已经从单纯的浅层预测加速，逐渐发展成候选树、循环深度、KV 状态和 Serving 执行布局的联合优化问题。**

而我们下一步应该重点研究的，不是再造一个 LoopSpec 或 LoopFill，而是把这些已经存在的投机机制作为基础，研究如何在高并发 Serving 中统一管理多个请求的 Speculative Work。

这条路线也最符合我们之前确定的目标：以 SGLang 为基础，做真正有系统贡献的 Loop Transformer 高负载 Serving 工作。

<MemoryCite />

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>思考一个问题：像LoopFill这类工作，把不同的draft路径组织成树，实际上任何一个工作的draft路径都能画成一个树。LoopFill这类工作相较于Wavefront这类只做一条draft线的思路有什么优势？它的优势来源到底是每轮做更多的draft（也就是树的宽度增加）还是说来自提前检查到错误并纠正错误的draft路径（purn的时机）？如果Wavefront这类单分支的投机解码加上和Loopfill这种工作一样的验证频率，能有多少更好的表现？</strong></p></td></tr></tbody></table>

我认为这是一个非常关键的问题，而且它实际上关系到我们应该如何评价 LoopFill 的算法贡献，以及下一步是否真的需要引入 Draft Tree。

先给出我的核心判断：

**LoopFill 相对于 WaveFront 的潜在优势，不能简单归因于 Tree 比 Linear Draft 更强。它至少包含两个相互独立的因素：**

1. **Branching Gain（分支收益）**：同一个位置保留多个 Draft 候选，增加正确路径被覆盖的概率。
2. **Correction Gain（纠错收益）**：利用中间 Loop 更早发现错误，及时修改后续 Draft 的依赖前缀，避免在错误路径上继续浪费计算。

这两种收益并不等价。甚至存在一种情况：Tree 比 Linear Draft 更宽，但实际加速反而更差；也存在另一种情况：完全不增加分支，只提高验证频率，就可以获得相当大的收益。

我建议把你的问题拆成三个实验变量：

- Draft Width：每轮允许多少个候选。
- Verification Frequency：每经过多少个 Loop 做一次检查。
- Correction Policy：检查失败后，是立即替换、回滚，还是保留其他候选分支。

只有把这三个变量分开，才能知道 LoopFill 的收益究竟来自哪里。

## 1. 首先纠正一个概念：Tree 本身并不是算法优势

你说得对。

任何一条 Draft 路径：

\[
x_1\rightarrow x_2\rightarrow x_3\rightarrow x_4
\]

都可以表示成一棵退化的树（每个节点只有一个子节点）。

所以，不能以「LoopFill 使用 Tree，WaveFront 使用 Linear Draft」来描述两者的本质区别。

真正需要区分的是三个维度：

| 维度 | 含义 | 代表性参数 |
|---|---|---|
| Horizon | 一次能提前启动多少个未来 Token Position | Draft Path Length |
| Branching | 一个 Prefix 下保留多少个不同的候选 Token | Branch Factor |
| Pruning/Verification | 什么时候判断候选不值得继续计算 | Pruning Interval |

还有一个容易忽略的区别：WaveFront 虽然每个位置只有一条 Draft 路径，但它本身也同时维护多个处于不同 Loop 深度的 Token Position。它并不是一次只计算一个候选 Token。

因此，我们真正比较的是：

- WaveFront：多个 Token Position 的单路径流水线。
- LoopFill：多个 Token Position 的多路径流水线，并且可以通过上下文直接生成更远的未来位置。

## 2. LoopFill 的真实优势是什么？

我重新按照论文的执行过程拆解一下。

### 2.1 WaveFront：下一个位置必须等待当前位置产生浅层预测

假设：

- 总 Loop 深度 \(T=4\)。
- Draft Depth \(d=1\)。

WaveFront 的执行：

**WaveFront：单路径流水线**

1. **Step 0**

Position 1 开始计算。

2. **Step 1**

Position 1 得到浅层预测 A，启动 Position 2。

3. **Step 2**

Position 2 得到浅层预测 B，启动 Position 3。

4. **Step 3**

Position 3 得到浅层预测 C，启动 Position 4。

5. **Step 4**

Position 1 完成 Full-depth Verification。如果 A 正确，提交 A；如果错误，替换为正确 Token，并 Flush 后续依赖位置。

这里有一个非常重要的性质：

**即使所有 Draft 都正确，相邻 Token Position 的启动时间间隔仍然是一个 Loop Step。**

一般情况下：

\[
\Delta_{\text{WaveFront}}=d
\]

在全部预测正确的理想状态下，单位 Token 所需的循环调用数为：

\[
\gamma_{\text{WaveFront}}=\frac{T}{d}
\]

当 \(T=4,d=1\) 时，上限为 4。

WaveFront 的关键是把不同位置的 Loop 计算交错起来，而不是让同一个位置的计算变少。

### 2.2 LoopFill：通过 Suffix Retrieval 提前启动多个未来位置

LoopFill 的关键变化是：它不必等 Position 1 完成 Loop 1，才能启动 Position 2。

假设上下文中存在：

```text
Current Prefix
     |
     +-- A
          |
          +-- B
               |
               +-- C
                    |
                    +-- D
```

Suffix Retrieval 可以一次获得这条候选序列。

在 Step 0，它就能让 A、B、C、D 对应的候选位置开始计算。

**LoopFill：提前启动多 Token Position**

示意：T=4，Suffix 提供了完整的正确候选链

<table columnSizing="equal">
<table-row>
<table-cell width="22%">
Step
</table-cell>
<table-cell>
Position 1
</table-cell>
<table-cell>
Position 2
</table-cell>
<table-cell>
Position 3
</table-cell>
<table-cell>
Position 4
</table-cell>
</table-row>
{#each [{s:"0",v:["L1","L1","L1","L1"]},{s:"1",v:["L2","L2","L2","L2"]},{s:"2",v:["L3","L3","L3","L3"]},{s:"3",v:["L4","L4","L4","L4"]}] as r}
<table-row>
<table-cell>
{r.s}
</table-cell>
{#each r.v as v}
<table-cell>

{v}

</table-cell>
{/each}
</table-row>
{/each}
</table>

*每个候选位置从同一时刻开始，分别推进自己的 Loop。真实算法还会混合浅层 Draft 和不同深度的节点。*

在这个理想例子里，四个位置可以一起完成 Full-depth 计算。

这就是 LoopFill 论文中最重要的一个理论区别：

- WaveFront 的相邻正确 Token 计算启动间隔至少为 \(d\)。
- Suffix Draft 命中时，LoopFill 可以让下一个 Token Position 在当前 Position 的计算启动时就开始。

也就是：

\[
\Delta_{\text{suffix hit}}=0
\]

这比单纯增加分支宽度更加重要。

因为它直接突破了单纯依靠浅层 Loop Prediction 的流水线启动间隔限制。

### 2.3 那么 Tree 的分支宽度有什么作用？

上面那个例子只需要一条正确的 Suffix Path，甚至不需要真正的分叉。

但是现实中，Suffix Retrieval 并不保证预测正确。

假设：

```text
              Root
             /    \
            A      B
           / \     |
          C   D    E
         /         |
        F           G
```

如果实际正确路径是：

```text
Root → B → E → G
```

只保留 A 这一条路径，后续计算全部浪费。

保留 B 分支，就能在 Root 完成验证时直接复用 B、E、G 已经完成的计算。

因此 Branching 的真正价值是：

**提高正确路径在已经计算过的候选集合中存在的概率。**

它不一定增加理想情况下的流水线速度上限，但能提高实际情况下达到这个上限的概率。

这两个作用应该分开：

- 多 Token Horizon：让未来位置更早开始计算。
- Branching：让正确的未来路径更可能被保留下来。

LoopFill 的 Tree 同时提供了这两个能力。

---

## 3. LoopFill 的 Pruning 究竟做了什么？

这里我认为需要纠正一个容易产生的误解。

LoopFill 的 Pruning 并不等于「每经过一个 Loop，就用真正的 Target Verification 检查 Draft 是否正确」。

它实际有两种不同的判断。

**第一种：Shallow Prediction 更新候选权重。**

当一个节点到达指定的浅层深度 \(d\)，LoopFill 用该位置的模型预测更新子节点的权重：

- Top-K 候选保留模型概率。
- 不在 Top-K 中的候选权重置零。
- 这些节点及其后代的路径分数也会变为零。

**第二种：Top-N 节点剪枝。**

在浅层预测更新或者 Root 发生变化之后，重新计算整棵树的路径分数，只保留分数最高的 N 个节点。

其路径分数是：

\[
s(v)=s(parent(v))\cdot w(v)
\]

这样可以保证保留一个节点时，也保留它通往 Root 的祖先节点。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649)

但要注意：

<badge color="warning">不是最终正确性验证</badge>

浅层预测并不能保证一个候选一定错误，也不能保证它一定正确。

真正决定输出的，仍然是 Root 的 Full-depth Prediction。

当 Root 完成全部 T 个 Loop：

1. 得到真实应该输出的 Token。
2. 查看 Tree 中是否有与该 Token 对应的 Child。
3. 如果有，将 Child 提升为新 Root，保留其已经完成的 Loop 计算和后代。
4. 如果没有，则创建新的 Root，从头开始计算。

这才是最终的验证与纠错机制。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649)

所以，我会把 LoopFill 的 Pruning 理解为：

**基于中间预测的候选资源管理，而不是提前获得了真正的 Full-depth Correctness。**

它主要是在控制错误候选消耗多少 GPU 资源。

这与 WaveFront 的错误处理方式有区别。WaveFront 在 Full-depth Mismatch 后 Flush 后方尚未完成的位置，最大清除 \(W-1\) 个在途位置。它已经具备有界的错误恢复机制，并不是一直让错误路径无限执行。[WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2609.23033)

---

## 4. 用数学分析：到底哪部分收益更大？

LoopFill 论文有一个非常有价值的理论公式，可以直接用于回答这个问题。

定义：

- \(T\)：完整 Loop 深度。
- \(d\)：浅层 Draft 深度。
- \(p_s\)：Suffix Draft 命中正确 Token 的概率。
- \(\alpha\)：Suffix Miss 时，Shallow Draft 命中正确 Token 的条件概率。

根据论文的单请求、容量充足的分析：

\[
\Delta_{\mathrm{LF}}
=(1-p_s)[\alpha d+(1-\alpha)T]
\]

这里 \(\Delta\) 是相邻正确 Token 计算启动之间的平均 Loop Step 间隔。

于是：

\[
\boxed{
\gamma_{\mathrm{LF}}
=
\frac{T}
{(1-p_s)[\alpha d+(1-\alpha)T]}
}
\]

这个公式非常有启发性。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649)

它实际上把三种情况分开：

| 情况 | 启动下一个正确位置的延迟 |
|---|---:|
| Suffix 命中 | 0 |
| Suffix 未命中，Shallow 命中 | \(d\) |
| 两者都未命中 | \(T\) |

我们看论文给出的 Ouro-2.6B 实际 Trace：

\[
T=4,\quad d=1
\]

\[
p_s=0.510,\quad \alpha=0.796
\]

代入：

\[
\Delta_{\mathrm{LF}}
=0.49(0.796+0.204\times4)
=0.7899
\]

因此：

\[
\gamma_{\mathrm{LF}}\approx5.06
\]

而单纯使用浅层 Draft 的理论上限是：

\[
\gamma_{\mathrm{WFD}}\leq\frac{4}{1}=4
\]

**理想化启动效率对比**

 | **4.00** | **Single-path** |
WaveFront 上限
 |
 |
 | **5.06** | **Suffix + Shallow** |
LoopFill 理论估计
 |

Relative throughput: 79.05%

理想化启动效率提高约 26.5%

*这里比较的是 Loop-Normalized Mean Accepted Length，不是实测 TPS，也不是端到端加速比。理论分析假设单请求且有足够计算容量。*

这个结果说明：

**LoopFill 的一个关键优势是能够把相邻正确 Token 的计算启动间隔从至少一个 Loop Step 降到零，而不是仅仅更早发现错误。**

而且这个提升不需要树有很大的分支宽度。一条命中的多 Token Suffix Path 就能产生这种收益。

## 5. 实际实验也能帮助我们区分这两种收益

LoopFill 论文的 Ablation Study 非常有价值。

### 5.1 增加 Draft 数量并不意味着无限加速

在 Huginn-3.5B、并发 16 的实验中：

- 每个 Shallow Draft 的 Top-K 设为 2。
- Suffix 每次最多加入 4 个节点。
- 每个 Request 最多保留 N 个 Draft Node。

实验发现：

| Node Budget | 效果 |
|---|---|
| N=8 | 候选不足 |
| N=16 | 吞吐最佳 |
| N=32 | 单请求还有收益 |
| N=64 | 高并发吞吐明显下降 |

N 从 16 增加到 64，Huginn 的吞吐下降 43%，Ouro 下降 37%。

原因是每个 Draft Node 都会占用 Loop Block 的计算资源，更多候选意味着更多 GPU 工作。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649)

这说明：

**Tree 的宽度是一个资源预算，而不是越宽越好。**

### 5.2 增加一个浅层 Draft Depth，收益却很明显

LoopFill 还做了一个很有意思的消融：

原本使用 \(d_1\)，再增加一个更深的 Draft Depth \(d_2\)。

结果：

- Huginn 吞吐提高 22%。
- 新增的 \(d_2\) 首次提出的候选，最终贡献了 Huginn 11%、Ouro 5% 的输出 Token。
- 在 Translation 场景中，这个比例达到 25%–26%。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649)

而在 B=16 的消融中，去掉第二个 Draft Depth 后：

- Huginn 的 \(\gamma\) 下降 29%–32%。
- Ouro 的 \(\gamma\) 下降 12%–16%。
- 每个输出 Token 的 Loop 计算量反而增加。

这说明多深度候选确实有价值，但它不完全等于更频繁的错误检查。

它还提供了新的候选来源，增加了正确路径被发现的机会。

### 5.3 两种 Draft 来源都在发挥作用

LoopFill 统计最终被验证匹配的候选来源：

- Suffix Draft：38%–43%。
- Shallow Draft：55%–57%。

这意味着 Suffix 并不是一个偶尔命中的辅助机制，而是承担了相当大比例的正确 Token 提供工作。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649)

另外，在当前 Token 被提交时，下一 Token 对应的 Root 已经完成全部 Loop 计算的比例：

- Huginn：41%。
- Ouro：38%。

这直接体现了多 Token 提前启动的价值。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649)

因此，实验支持这样一个结论：

LoopFill 的提升来自多个机制的组合，不能简单归因于 Pruning 更及时。

---

## 6. 回到你的反事实问题：WaveFront 加上 LoopFill 一样的验证频率，会怎样？

我认为要分两种情况。

### 情况 A：仍然只有一条 Draft 路径，只增加中间检查

假设：

- \(T=4\)。
- \(d_1=1\)。
- \(d_2=2\)。
- 只保留一个活跃候选。

执行方式：

```text
Root
  |
  | Loop 1
  v
Draft A
  |
  +---- 启动 A 的后续计算
  |
  | Loop 2: Intermediate Check
  v
如果预测仍为 A：继续
如果预测变成 B：Flush A 的后续依赖
                         |
                         v
                    启动 B 的后续计算
                         |
                         v
                    Full-depth Verify
```

这样做有什么好处？

- 如果 Loop 1 的预测不可靠，可以在 Loop 2 发现。
- 避免错误候选在后续 Loop 中继续消耗资源。
- 减少错误路径造成的无效计算。

但是它有一个无法解决的问题：

**即使你每一个 Loop 都检查一次，正确的下一个 Token 仍然只能在第一个可用的正确 Draft 产生之后启动。**

对于 \(d_1=1\) 的 WaveFront：

\[
\Delta_{\min}=1
\]

所以：

\[
\gamma_{\max}=T=4
\]

增加检查频率不能突破这个上限。

而且 WaveFront 已经限制了在途位置数量，错误时最多 Flush \(W-1\) 个部分计算的位置。因此，进一步检查能节省多少工作，取决于错误发生概率以及被 Flush 位置已经完成了多少计算。[WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2609.23033)

**我的预期：** 如果模型的浅层预测本来就很准确，额外检查带来的收益可能有限，甚至会因为额外的 LM Head、调度和状态管理开销而抵消收益。

但在低接受率场景下，它可能明显有价值。

### 情况 B：仍然只有一条路径，但允许提前产生多 Token Draft

这就不一样了。

例如，不使用 Tree，而是使用 Suffix Lookup 找到一条线性序列：

```text
Root → A → B → C → D
```

不保留任何兄弟分支。

只要这条路径正确，就能像 LoopFill 一样，让多个未来位置同时启动。

这时即使没有 Branching，也能获得最重要的零启动间隔收益。

如果路径错误，则通过浅层检查或者 Full-depth Verification 进行纠正。

我认为这是一个特别重要的对照实验：

**LoopFill 的核心加速能力是否可以由 Multi-token Linear Draft 实现？**

如果可以，那么 Tree 的主要贡献就不在于树形结构本身，而在于多来源候选的覆盖能力、状态复用和资源管理。

---

## 7. 我建议做一个严格的对照实验

如果我们要真正弄清楚 LoopFill 的贡献，我不会直接拿 WaveFront 和 LoopFill 比较，而是设计下面五组。

**实验矩阵：拆分 Horizon、Branching 和 Pruning**

<badge>Baseline A</badge>
**WaveFront**

Top-1 Shallow Draft，Full-depth Verification，单路径。

---

<badge>Baseline B</badge>
**WaveFront + Multi-depth Check**

单路径，增加 \(d_1,d_2\) 检查，允许替换 Draft，但不保留备用分支。

---

<badge color="info">Ablation C</badge>
**Linear Multi-token Draft**

使用 Suffix Retrieval 生成一条多 Token 候选链，不做 Branching，保留 Full-depth 验证。

---

<badge color="info">Ablation D</badge>
**Multi-branch Draft Tree**

保留多个候选分支，但关闭中间浅层 Pruning，只在固定预算处裁剪。

---

<badge color="success">Full Method</badge>
**LoopFill**

Multi-source Draft + Branching + Dynamic Pruning + State Reuse。

其中，B 和 C 是最关键的两个对照：

- A→B：只研究提前检查的价值。
- A→C：只研究多 Token 提前启动的价值。
- C→D：研究增加分支是否有额外收益。
- D→Full：研究动态 Pruning 的价值。

### 实验控制条件

我认为必须同时控制两种预算：

1. 相同的每请求最大 Draft Node 数量 N。
2. 相同的实际 Loop Pass 预算，统计被丢弃的计算。

不能只控制 N，因为不同算法可能产生完全不同的无效计算量。

建议记录：

| 指标 | 研究目的 |
|---|---|
| Loop Passes / Output Token | 实际计算成本 |
| \(\gamma\) | 正确 Token 的推进效率 |
| Correct Path Coverage | 正确路径被保留的概率 |
| Mean Start Interval | 相邻 Token 的启动间隔 |
| Pruned Nodes | 被剪枝的节点数量 |
| Wasted Loop Passes | 错误路径消耗的计算 |
| Reused Completed Loops | 提交时复用的计算量 |
| TPS / P50 / P99 | 实际 Serving 收益 |

另外要分别测 B=1、B=4、B=16。因为 LoopFill 已经证明了：单请求下增加节点可能有效，高并发下却可能抢占其他请求的计算资源。

---

## 8. 最终判断：我认为最值得研究的不是 Tree，而是 Speculation Horizon

把上面的讨论进一步抽象，我认为有三个真正重要的变量：

**① Speculation Horizon**

一次能够提前启动多远的未来 Token？

决定能否突破 WaveFront 的启动间隔限制。

---

**② Candidate Coverage**

在已经启动的未来位置中，正确路径是否被保留？

决定多 Token 提前计算的成功概率。

---

**③ Speculation Waste**

错误候选在被淘汰前浪费了多少 GPU 计算？

决定实际吞吐，以及高并发下的资源效率。

我会给出以下判断：

| 机制 | 对性能的主要影响 | 是否能单独突破 WaveFront 上限 |
|---|---|---|
| 增加验证频率 | 降低错误路径浪费 | 否 |
| 增加分支宽度 | 提高正确路径覆盖率 | 不一定 |
| 增加多 Token Horizon | 提前启动未来位置 | **可以** |
| 更好的 Pruning | 控制额外计算成本 | 否，但能提高实际收益 |
| 保留已完成的子树状态 | 减少重复计算 | 可以提高实际收益 |

**我最想强调的一点：**

LoopFill 最值得学习的地方，不是把 Draft 从一条线变成一棵树，而是让未来多个 Token Position 可以在当前 Token 尚未完成 Full-depth Verification 时就开始计算。

Tree 是实现多来源候选组织、路径覆盖和状态复用的一种有效数据结构，但并不是这个加速原理的必要条件。

对于我们自己的 Serving 工作，我甚至更倾向于先研究：

**能否在不增加大量 Branching 的情况下，通过多来源的 Linear Draft、动态 Horizon 和早期纠错，获得接近 LoopFill 的推进效率，同时显著减少每个 Request 的额外计算预算？**

如果这条路线成立，它可能比直接复制 LoopFill 的 Tree 更适合高负载 Serving。因为我们真正需要优化的不是单请求能够产生多少 Draft，而是单位 GPU 计算资源最终能够提交多少正确 Token。

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>从投机树的角度，分析每一篇论文。从一个统一的结构分析所有的工作</strong></p></td></tr></tbody></table>

# 从 Speculative Tree 视角统一分析 Loop Transformer 的投机解码论文

这次我建议换一种分析方式：不再按照 Draft 来源、KV 优化、Serving 优化来分类，而是把**每篇论文都看成是在设计、维护和执行一棵 Speculative Tree（投机树）**。

这样有一个好处：即使论文没有显式构建 Tree，我们也可以把它表示成一棵树，再比较它到底改变了树的哪个属性。

例如：

- WaveFront 是不是一棵树？是，只不过每个节点最多只有一个有效子节点。
- LoopSpec 的第二候选是什么？是某个节点上的额外分支。
- CopyLoop 的上下文复制是什么？是一次性扩展出一条较长的候选路径。
- LoopFill 的多来源候选是什么？是多个 Draft Source 对同一棵树进行扩展。
- LoopAhead 的 Pause/Resume 是什么？是对树节点的执行状态进行管理。
- LoopCache 的动态更新是什么？是改变节点的预测和执行进度，并重新安排节点所依赖的 KV 状态。
- PackLoop 是什么？主要不是改变逻辑树，而是改变树节点在 GPU 上的物理执行组织。

我认为应该先定义一个统一的树模型，再逐篇分析。这样最终可以回答一个更重要的问题：

**这些论文究竟是在优化 Tree 的生成、Tree 的质量、Tree 的剪枝、Tree 的执行，还是 Tree 的状态复用？**

---

## 一、统一模型：Loop Speculative Tree

首先定义一棵投机树：

\[
\mathcal T=(V,E)
\]

每个节点 \(v\) 不只是一个候选 Token，而是一个完整的投机执行状态。

我建议统一使用以下节点描述：

\[
v=
(x_v,\;p_v,\;d_v,\;h_v,\;k_v,\;s_v)
\]

| 字段 | 含义 |
|---|---|
| \(x_v\) | 当前节点预测的 Token |
| \(p_v\) | 父节点，即它依赖的 Prefix |
| \(d_v\) | 已经完成的 Loop 深度 |
| \(h_v\) | 候选预测的概率或置信度 |
| \(k_v\) | 节点对应的 KV / Hidden State 状态 |
| \(s_v\) | 节点当前执行状态：等待、运行、暂停、完成、淘汰 |

一条从 Root 到 Leaf 的路径：

\[
P=(v_1,v_2,\ldots,v_n)
\]

代表一条完整的未来 Token 序列。

但是这里有一个 Loop Transformer 特有的问题：

**同一个 Token 节点，可能拥有不同的 Loop 计算进度。**

例如：

```text
Root
  |
  A (Loop 1)
  |
  B (Loop 2)
  |
  C (Loop 1)
```

B 已经完成两轮计算，C 只完成一轮。因此即使它们都属于同一条 Draft Path，也不能简单地将其视为一个已经统一完成的计算任务。

此外，我们还需要区分：

- 逻辑树：哪些 Token 路径存在。
- 计算树：哪些节点已经执行了多少 Loop。
- KV 状态：节点的 Prefix 使用哪种深度的 KV。
- 物理执行布局：哪些节点能放进同一个 GPU Batch / Row。

这四者不应该混为一谈。

## 二、统一的论文分析框架

后面每篇论文都使用同样的八个维度。

**Speculative Tree Analysis Framework**

1. **Tree Construction — 如何生成树？**

Draft 从哪里来？一次产生一个 Token，还是多个 Token？是否存在多个候选来源？

2. **Tree Topology — 树长什么样？**

线性链、宽树、深树、多来源树？分支出现在哪里？

3. **Node Scoring — 如何评价节点？**

使用模型概率、上下文频率、置信度，还是中间 Loop 的反馈？

4. **Verification — 如何验证？**

在哪个 Loop 深度验证？是浅层近似判断，还是 Full-depth 精确判断？

5. **Pruning & Correction — 如何剪枝和纠错？**

何时淘汰节点？错误节点能否替换？是否保留其他分支？

6. **Execution — 如何执行树？**

按路径串行、按深度合批，还是按 KV Row 积累节点？

7. **State Reuse — 如何复用状态？**

节点升级为 Root 时，已经完成的 Loop、KV 和 Hidden State 能否保留？

8. **Optimization Objective — 最终优化什么？**

最大化正确 Token 数、减少 Loop Pass、减少 KV 读取，还是最大化高负载 Serving 吞吐？

其中最重要的是把 Tree 的四种收益分开：

\[
\boxed{
\text{Tree Gain}
=
\text{Coverage}
+
\text{Horizon}
+
\text{Correction}
+
\text{Reuse}
}
\]

- Coverage：分支多，正确路径更容易存在。
- Horizon：路径长，未来 Token 能更早开始计算。
- Correction：更早发现错误，减少无效计算。
- Reuse：节点成为正式输出后，已经完成的计算不需要重做。

这四项是我们分析所有论文的统一坐标系。

## 三、逐篇论文分析

先给出总览，后面再逐篇展开。

| 论文 | 逻辑树结构 | Draft 来源 | 验证方式 | 最核心的 Tree 创新 |
|---|---|---|---|---|
| LoopSpec | 稀疏二叉分支 | Shallow Readout | Full-depth Cascade | 失败时增加备用分支 |
| WaveFront | 线性链 | Shallow Readout | Full-depth | 多深度位置组成持续流水线 |
| CopyLoop | 线性链 | Context Copy | Shallow Screening + Full-depth | 提前生成长路径 |
| LoopAhead | 通用分支树 | Learned Drafter + Native | Intermediate Feedback + Full-depth | 节点暂停、恢复、共享 |
| LoopFill | 多来源分支树 | Suffix + Shallow Readout | Shallow Pruning + Full-depth | 统一树、路径评分、Top-N |
| LoopSkim | 多条独立链（Forest） | Context + Optional Head | Multi-depth Check | 多级纠错 |
| DAS / DAS-Wave | 线性候选链 / Block | Parallel Refinement | 独立 Full-depth | 提高候选节点质量 |
| LoopCache | 动态单路径 | Intermediate Readout | Exact KV Branch | 动态替换路径、降低 KV 开销 |
| PackLoop | 线性链 / Row-packed Block | Context Copy + Readout | Per-loop Screening | 改变节点物理执行布局 |

这里有一个重要发现：**真正显式设计一般化 Speculative Tree 的主要是 LoopAhead 和 LoopFill。LoopSpec 只做有限的备用分支，其余不少工作实际上是在优化线性链。**

### 1. LoopSpec：在错误位置增加一个备用分支

<Entity value="LoopSpec" category="other" disambig="Pipelined Self-Speculative Decoding for Looped Transformers"/>

arXiv:2609.17184

<badge color="info">稀疏分支树</badge>

**① Tree Construction**

LoopSpec 首先在浅层 \(d_1\) 产生一个候选：

\[
Root \rightarrow A
\]

如果继续执行到更深的 \(d_2\)，发现对 A 的信心下降，就可能产生另一个候选 B：

```text
          Root
            |
            A
           /
          B
```

上面只是逻辑关系示意。准确地说，A 和 B 是同一 Token Position 的两个兄弟候选：

```text
           Root
           /  \
          A    B
```

第二候选来自残差分布：

\[
q_2=p_{d_2}\ominus p_{d_1}
\]

也就是从更深层的预测分布中扣除第一候选已经覆盖的部分，针对第一候选被拒绝的情况产生补充 Proposal。

**② Node Scoring**

它不是对整棵树做 Top-N 排序，而是根据两个 Proposal 的分布和 Gating 条件决定是否创建备用分支：

\[
p_{d_2}(A)<p_{d_1}(A)
\]

当深层 Readout 对 A 的信心下降时，才打开 Gate。

**③ Verification & Pruning**

在 Full-depth：

1. 首先验证 A。
2. A 被接受，就保留 A 的后代，删除 B 的子树。
3. A 被拒绝，就验证 B。
4. B 被接受，就保留 B 的后代。
5. 两者都失败，才重新启动一条新路径。

**④ State Reuse**

最重要的地方是：如果 A 失败而 B 被接受，B 已经提前完成了一部分计算，不需要从头开始。

**⑤ 从 Tree 视角评价**

LoopSpec 的贡献是减少错误候选导致的 Pipeline Restart。

但它并没有解决一般性的多分支候选搜索问题：

- 每个位置通常只有一个主候选。
- 只有必要时增加一个备用候选。
- 不进行任意宽度的 Tree Expansion。
- 不做中间深度的提前正确性验证，第二 Proposal Depth 是候选产生时机，不是验证时机。

[LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](https://arxiv.org/html/2609.17184)

**定位：有限分支的错误恢复机制。**

---

### 2. WaveFront：线性树的流水线执行

<Entity value="WaveFront Decoding" category="other" disambig="Parallelized Self-Speculative Decoding for Looped Language Models"/>

arXiv:2609.23033

<badge>Linear Chain</badge>

**① Tree Construction**

每次 Shallow Readout 产生一个下一个 Token：

\[
v_0\rightarrow v_1\rightarrow v_2\rightarrow v_3
\]

没有兄弟候选。

但这不代表 GPU 上只有一个活跃节点。

假设 \(T=4,d=1\)，WaveFront 可以同时让：

- \(v_0\) 执行 Loop 4。
- \(v_1\) 执行 Loop 3。
- \(v_2\) 执行 Loop 2。
- \(v_3\) 执行 Loop 1。

它们处于同一条逻辑链上的不同位置。

**② Node Scoring**

没有通用的 Tree Scoring。候选由 Shallow Readout 决定。

**③ Verification & Pruning**

只在 Full-depth 进行验证。

一旦 \(v_i\) 被拒绝，所有依赖 \(v_i\) 的后续节点都被 Flush。

```text
Root → A → B → C → D
        ↑
     Full-depth
       得到 X

Root → X
```

A 后面的 B、C、D 全部失效。

**④ State Reuse**

不同节点保留各自的 Hidden State 和 Loop 进度。正确候选被接受后，后面的计算可以继续使用。

**⑤ 从 Tree 视角评价**

WaveFront 优化的不是树搜索，而是线性链上不同节点的执行时序。

它解决了：

- Draft 与 Verify 交替执行的问题。
- 不同 Loop 深度不能一起合批的问题。
- 单请求下权重重复加载和串行执行的问题。

但它没有：

- 备用分支。
- 中间深度纠错。
- 多来源候选。
- 正确路径覆盖率优化。

它的核心是执行调度，不是 Tree Construction。[WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models](https://arxiv.org/html/2609.23033)

**定位：线性投机链的高效执行基线。**

---

### 3. CopyLoop：通过 Context Copy 提前延伸线性链

<Entity value="CopyLoop" category="other" disambig="Fast Looped Transformer Decoding via Context Copying and Shallow Screening"/>

arXiv:2610.38822

<badge>Long Linear Chain</badge>

**① Tree Construction**

CopyLoop 不再依赖每个位置的 Shallow Readout 逐个产生下一个 Token。

它通过上下文重复片段寻找一个 Suffix：

```text
Current Prefix
      |
      A
      |
      B
      |
      C
      |
      D
      |
      E
```

一次性复制多个未来 Token。

从逻辑 Tree 看，它仍然是一条链，而不是一般化的分支树。

LoopSkim 的论文对已有方法的统一比较，也将 CopyLoop 标记为一个 Draft Chain，而非 Tree。[CopyLoop: Fast Looped Transformer Decoding via Context Copying and Shallow Screening](https://arxiv.org/abs/2610.38822), [LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/html/2611.19896)

**② Node Scoring**

主要依靠上下文中的 Suffix 匹配，而不是为每个节点维护多个模型概率分支。

**③ Verification & Pruning**

CopyLoop 在浅层进行 Screening：

- 保留浅层 Readout 与 Draft 一致的最长前缀。
- 发现第一个不一致位置时，用模型 Readout 替换它。
- 后续依赖位置重新开始。
- 继续向 Full-depth 推进。

论文所比较的设置中，Ouro 在 Loop 1 检查，Raven 在 Loop 4 检查。[LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/html/2611.19896)

**④ State Reuse**

通过 Continuous Recurrent Scheduling，让较早的候选继续 Full-depth 计算，新候选块同时开始计算。

**⑤ 从 Tree 视角评价**

CopyLoop 的核心是增加 Horizon，而不是 Branch Factor。

它能够让未来更多位置提前进入流水线，但只保留一条路径。

因此它的优势主要来自：

- 更早产生多个未来 Token。
- 利用浅层 Screening 减少错误链的浪费。
- 让新旧 Block 并行执行。

它无法像 LoopFill 那样同时保留多个候选 Token 的兄弟分支。

**定位：长链 Draft + 早期筛选。**

---

### 4. LoopAhead：真正的动态 Speculative Tree

<Entity value="LoopAhead" category="other" disambig="Speculating Ahead for Faster Decoding in Looped Language Models"/>

arXiv:2610.21594

<badge color="success">General Candidate Tree</badge>

这是 Tree 设计最值得研究的一篇。

**① Tree Construction**

LoopAhead 有两个候选来源：

- Native Proposal：模型早期 Loop 的原生预测。
- LAD：训练得到的 Lookahead Drafter，基于 Early Loop Hidden States 和 Native Anchor 一次预测多个未来 Token。

它们被组织到同一棵树中。

```text
                   Root
                     |
              Native Anchor A
                 /        \
          Native B        LAD B'
             |                |
          Native C          LAD C'
           /   \
          D     E
```

这是一个概念示意。实际情况下，同一个父节点下可以存在多个候选 Token。

一个很重要的设计是：

**如果不同 Draft Source 对同一个 Parent 产生相同 Token，就合并为同一个节点。**

所以 LoopAhead 不只是把多个 Draft Chain 放在一起，而是进行了计算共享。

每个节点还保存：

- Parent。
- Hidden State。
- KV State。
- 已完成的 Loop 深度。

[LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.org/html/2610.21594)

**② Node Scoring**

LoopAhead 不使用 LoopFill 那样的单一 Path Score + Top-N 排序机制。

它有两种预算：

- \(B_{\mathrm{ret}}\)：整棵树允许保留多少节点。
- \(B_{\mathrm{exe}}\)：每个 Batch 实际执行多少节点。

此外，节点是否有资格执行，取决于其祖先路径是否与 Intermediate Feedback 冲突。

**③ Verification & Pruning**

这是 LoopAhead 最重要的部分。

Intermediate Loop 会检查 Parent 对 Child 的预测。

假设：

```text
Root → A → B → C
```

某个中间 Loop 发现 A 的预测与 Target Feedback 冲突。

LoopAhead 不一定立即删除整条分支，而是：

- Suspend 冲突路径。
- 保留其 Hidden State、KV State 和已完成 Loop 深度。
- 如果后续反馈解除冲突，Resume。
- 如果 Root 向前推进，使节点进入受保护区域，也可以恢复执行。

Full-depth Verification 最终决定提交 Token，并删除其他竞争子树。

[LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.org/html/2610.21594)

**④ State Reuse**

这是 LoopAhead 和普通 Draft Tree 的重要区别。

它可以保留暂停节点的计算状态，而不只是保留 Token 序列。

同时，多个来源生成的相同节点可以共享计算。

**⑤ 从 Tree 视角评价**

LoopAhead 主要优化：

- 多分支覆盖率。
- 中间反馈。
- 动态执行预算。
- 节点暂停与恢复。
- 多来源计算共享。

它是我们研究 Global Speculation Forest 时最值得借鉴的工作之一。

但它也有代价：

- 需要训练 LAD。
- 节点状态管理更复杂。
- 分支数量和执行预算需要控制。
- 暂停的分支仍然占用一定状态存储空间。

**定位：带有动态执行状态管理的 Learned Speculative Tree。**

---

### 5. LoopFill：双 Draft Source 统一到同一棵树

<Entity value="LoopFill" category="other" disambig="Pipelined Multi-Token Speculative Decoding for Looped Transformers"/>

arXiv:2611.19649

<badge color="success">Dual-source Tree</badge>

LoopFill 是我们重点研究过的工作。

**① Tree Construction**

它有两个主要 Draft Source：

A. Suffix Retrieval：

- Local Suffix Tree：当前 Request 的 Prompt 和已生成内容。
- Global Suffix Tree：已完成其他 Request 的输出。

B. Shallow Loop Prediction：

- 某个节点到达指定浅层深度。
- 通过 LM Head 产生 Top-K 子节点。

两种来源共同扩展同一棵树。

```text
                       Root
                      /    \
              Suffix A    Shallow B
                  |          /  \
              Suffix C     D    E
                /   \
               F     G
```

两种来源可以在同一 Parent 下产生相同 Token，这种情况会合并节点，只计算一次。

**② Node Scoring**

这是 LoopFill 最有辨识度的设计。

Suffix 节点的 Edge Weight 来源于上下文频率：

\[
w(v)=\min(1,cq(v))
\]

Shallow Draft 到达指定深度后，子节点的 Weight 被模型概率更新：

\[
w(v)=p_d(v\mid prefix)
\]

整条路径的分数为：

\[
s(v)=\prod_{u\in path(root,v)}w(u)
\]

然后：

\[
\mathcal D
=
\{root\}
\cup
TopN(V,s)
\]

也就是说，它将不同来源的节点放在同一套评分标准下竞争计算资源。

**③ Verification & Pruning**

这里一定要注意：

LoopFill 的浅层 Pruning 不等于 Full-depth Correctness Verification。

浅层 Readout 只是更新节点权重，然后进行 Top-N 剪枝。

真正的输出由 Root 的 Full-depth Readout 决定。

**④ State Reuse**

如果 Root 最终输出 A：

- 找到 Tree 中对应的 Child A。
- 将 A 提升为新 Root。
- 保留 A 已经完成的 Loop。
- 保留 A 的所有有效后代。
- 删除其他兄弟分支。

如果没有匹配的 Child，就从新 Root 重新开始。

[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.org/html/2611.19649)

**⑤ 从 Tree 视角评价**

LoopFill 的创新主要集中在四件事：

1. Multi-source Tree Construction。
2. Path-score-based Node Ranking。
3. Node-budget-based Pruning。
4. Root Promotion and State Reuse。

相比 LoopAhead：

| 维度 | LoopAhead | LoopFill |
|---|---|---|
| Tree 来源 | Learned LAD + Native | Suffix + Shallow |
| 是否训练 | 是 | 否 |
| 节点评分 | Feedback / Execution Priority | Path Score |
| 中间反馈 | Suspend / Resume | 更新权重、剪枝 |
| 节点预算 | Retained + Executed Budget | Top-N |
| 状态复用 | 保留暂停节点、合并重复节点 | Root Promotion、保留后代 |

我认为 LoopFill 的主要贡献是**多来源候选的统一组织与路径预算管理**，而不是提出了一种新的 Full-depth Verification。

**定位：多来源候选树 + 路径评分 + 动态节点预算。**

---

### 6. LoopSkim：不增加一般分支，而是提高检查频率

<Entity value="LoopSkim" category="other" disambig="Lossless Multi-Depth Speculative Decoding for Looped Language Models"/>

arXiv:2611.19896

<badge color="info">Multi-depth Chain Forest</badge>

从 Tree 视角看，LoopSkim 非常有意思，因为它的核心贡献并不是 Tree Construction。

**① Tree Construction**

默认只有一条 N-gram Context Copy Chain：

```text
Root → A → B → C → D → E
```

可选地加入一个训练好的 Draft Head，形成第二条 Chain：

```text
Chain 1: Root → A → B → C
Chain 2: Root → X → Y → Z
```

因此更准确的描述是 Forest，而不是一棵合并后的通用分支树。

**② Node Scoring**

不做 LoopFill 式的全局 Path Score。

它根据不同检查深度下模型的 Readout，判断 Draft Chain 中哪些连续 Token 可以被 Admission。

**③ Verification & Pruning**

这是它最重要的贡献。

设检查深度：

\[
\Lambda=\{d,2d,\ldots,R\}
\]

每一轮：

1. Admission Depth 首先筛选 Draft Chain。
2. 允许通过的最长连续前缀进入 Pipeline。
3. 到达后续检查深度时，比较模型 Readout 与候选 Token。
4. 找到第一个不一致的位置。
5. 替换该位置，并丢弃后面依赖它的所有节点。
6. 继续执行剩余正确路径。

因此它把原本 Full-depth 才发生的错误发现，提前到了中间 Loop。

[LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/html/2611.19896)

**④ State Reuse**

正确前缀的计算状态可以继续保留；被纠正的位置之后的依赖计算需要丢弃。

**⑤ Fixed Gumbel Draws**

这是它区别于普通 Multi-depth Checking 的关键。

同一个 Position 在不同 Loop 深度使用同一组 Gumbel Noise，使得中间 Readout 与最终 Readout 可以进行一致的 Token 比较，同时保证最终 Sampling 分布正确。

[LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/html/2611.19896)

**⑥ 从 Tree 视角评价**

LoopSkim 主要改变的是：

- Verification Frequency。
- Pruning Timing。
- 错误路径的计算浪费。

它并没有提出一般化的多分支 Tree。

所以它是我们之前讨论的一个重要反例：

**不需要扩大 Tree 的宽度，也可能通过更好的剪枝时机获得明显收益。**

定位：多级检查的线性候选链 / 多链森林。

---

### 7. DAS / DAS-Wave：优化 Tree 节点的预测质量

<Entity value="Shallow Queries, Mature Values" category="other" disambig="Depth-Asynchronous Self-Speculation for Looped Transformers"/>

arXiv:2609.34538

<badge color="info">Node Quality / Prefix KV</badge>

DAS 与前面几篇的关注点不太一样。

它并不主要修改 Tree 的拓扑。

**① Tree Construction**

DAS-Wave 使用 Carried Parallel Refinement：

```text
Anchor → A → B → C → D
```

它会逐轮扩大 Active Window，并行更新多个 Token Position 的候选。

例如：

\[
W_j=\min(\gamma,W_{\mathrm{init}}+j)
\]

每轮增加新的位置，已经存在的位置保留 Hidden State 继续更新。

这里的 \(W_j\) 是候选序列的 Active Width，不是同一个 Parent 下的 Branch Factor。

所以从 Tree 角度看，它仍然主要是一条候选链，只是多个位置并行 Refinement。

**② Node Scoring**

它没有一般化的分支评分机制。

其核心是 Mature-V：

浅层 Draft Query 使用已经完成 Full-depth Verification 的 Prefix V：

\[
Q^{(r)} \cdot K^{(r)}, \quad V^{(R)}
\]

使浅层 Draft 读取更加成熟的 Prefix 信息。

在 DAS-Wave 的并行 Refinement 中，还研究了 Mature K/V 的组合。

**③ Verification & Pruning**

DAS-Wave 使用独立的 Full-depth Verifier。

验证输入是候选 Block，按顺序接受最长正确前缀；遇到第一个错误 Token，输出 Target Token，并丢弃后续候选。

**④ State Reuse**

保留 Carried Latent States 和已验证 Prefix 的 Full-depth KV。

但 Draft 过程中的临时 K/V 会在 Refinement Round 之间丢弃。

[Shallow Queries, Mature Values:Depth-Asynchronous Self-Speculationfor Looped Transformers](https://arxiv.org/html/2609.34538)

**⑤ 从 Tree 视角评价**

DAS 的贡献不是让树更宽，也不是更频繁剪枝。

它改变的是：

\[
\text{Node Quality}
=
f(\text{Draft State},\text{Prefix KV Depth})
\]

即让每个候选节点在计算成本不变的情况下，读取更有价值的 Prefix 信息，提高 Draft-Target Agreement。

**定位：候选节点质量优化 + 并行线性 Block 生成。**

---

### 8. LoopCache：在单路径上动态替换节点，并重构 KV 执行路径

<Entity value="LoopCache" category="other" disambig="Accelerating Long-Context Self-Speculative Decoding for Looped Transformers"/>

arXiv:2611.24301

<badge color="info">Dynamic Path + KV Scheduling</badge>

**① Tree Construction**

LoopCache 明确采用 Single Active Draft Trajectory。

例如：

```text
Root → A → B → C → D
```

随着 Loop 深度增加，模型会持续产生新的预测。

如果当前 Draft A 的置信度明显低于新候选 B：

```text
Root → A → B → C
       |
       | 中间 Loop 发现 B 更可信
       v

Root → B → C'
```

这里不是保留 A 和 B 两条分支，而是直接替换当前 Draft，并删除依赖 A 的后代。

**② Node Scoring**

采用新旧候选的 Logit Gap：

\[
\Delta z_r=z_r(B)-z_r(A)
\]

只有：

\[
\Delta z_r\geq\tau
\]

才更新 Draft。

这样可以避免预测在不同 Loop 之间反复切换，造成计算状态频繁失效。

**③ Verification & Pruning**

它有两条需要区分的执行路径：

- Spec Branch：使用当前周期指定的 KV Cache 进行低成本预测。
- KV Branch：使用正确的 Loop-specific KV Cache 进行精确计算和验证。

注意，这两条路径不是两个竞争 Token 分支，而是同一候选路径的近似执行与精确执行。

**④ State Reuse**

KV Branch 使用正确 KV 重新计算；当两条路径的 Loop 深度对齐时，可以合并相同计算。

另外，Selective Shallow-layer KV Decoupling 允许部分浅层保留独立 KV，以维持 Draft 质量。

[LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers](https://arxiv.org/html/2611.24301)

**⑤ 从 Tree 视角评价**

LoopCache 的核心是：

- 不扩大 Branch Factor。
- 动态替换路径节点。
- 避免错误节点继续向后传播。
- 优化 KV Cache 访问和精确状态恢复。

它解决的是单路径的质量与内存开销问题。

**定位：动态路径纠错 + 双执行路径 KV 优化。**

---

### 9. PackLoop：把 Tree 节点映射到高效的 GPU Row

<Entity value="PackLoop" category="other" disambig="Row-Packed Self-Speculative Decoding for Looped Language Models under Concurrency"/>

arXiv:2611.30205

<badge color="success">Physical Execution Layout</badge>

PackLoop 是从 Tree 视角看特别容易产生误解的一篇。

它没有提出一般化 Tree，而是研究候选 Token 应该如何放进 GPU 的执行结构。

**① Tree Construction**

它有两个来源：

- Loop 1 Readout 的下一个 Token。
- Context Copy 的多 Token Suffix。

例如：

```text
Root → A → B → C → D
```

逻辑上仍然是线性候选链。

**② Node Scoring**

没有一般化的 Tree Node Score。

它主要根据：

- 当前 Ready Cell 到达速率。
- KV Row 的读取成本。
- 错误候选造成的浪费风险。

决定什么时候推进一批候选。

**③ Verification & Pruning**

每个深层 Loop 的 Readout 都能检查下一个 Token。

发现错误时，替换错误 Token，删除依赖它的 Cells。

Full-depth 输出才提交。

**④ State Reuse / Execution**

这是 PackLoop 最重要的贡献。

它将计算组织成：

\[
Row = Request \times Loop
\]

一个 Row 中可以积累多个 Token Position（Cells）。

深层 Loop 等待 Ready Cells 积累到一定数量，再将它们作为 Block 推进。

**PackLoop 的物理执行布局**

每行表示同一个 Request 在对应 Loop 上的执行

<badge color="info">L1</badge>
{#each ["A","B","C","D"] as x}

{x}

{/each}

<badge color="success">L2</badge>
{#each ["A","B","C","D"] as x}

{x}

{/each}

<badge color="success">L3</badge>
{#each ["A","B","C","D"] as x}

{x}

{/each}

<badge color="success">L4</badge>
{#each ["A","B","C","D"] as x}

{x}

{/each}

*示意图：多个位置在相同 Request 的同一个 Loop Row 中执行。实际执行采用错开的 Block Pipeline，而非所有 Loop 同时执行整个矩阵。*

如果每个 Block 宽度为 \(Q\)，论文给出的 KV Row 读取次数近似为：

\[
1+\frac{T-1}{Q}
\]

而不是每个 Token 都需要单独读取 \(T\) 次。

它还引入 EOQ Admission：

\[
B^*=\sqrt{\frac{2a\rho}{\kappa}}
\]

动态决定是否等待更多 Cell 再执行。

轻负载时趋向 WaveFront；高负载、长上下文时趋向 Block Execution。[PackLoop: Row-Packed Self-Speculative Decodingfor Looped Language Models under Concurrency](https://arxiv.org/html/2611.30205)

**⑤ 从 Tree 视角评价**

PackLoop 改变的是：

\[
\text{Logical Nodes}
\longrightarrow
\text{Physical Rows and Cells}
\]

它不追求更高的正确路径覆盖率，而是降低每个候选节点的物理执行成本。

尤其值得注意的是，论文通过对相同 Speculative Work 使用不同 Layout 的消融，证明了布局本身的重要性。[PackLoop: Row-Packed Self-Speculative Decodingfor Looped Language Models under Concurrency](https://arxiv.org/html/2611.30205)

**定位：Speculative Work 的物理执行组织优化。**

---

## 四、把九篇论文放在统一的 Tree 坐标系里

现在可以进行横向对比。

### 4.1 Tree Topology：谁真正改变了树的形状？

**A. Linear Chain**

没有保留同一个 Parent 下的多个 Token 选择

{#each ["Root","A","B","C","D"] as x,i}

{x}

{#if i!==4}
<icon name="arrow-right" color="secondary" size="xs"/>
{/if}
{/each}

WaveFront、CopyLoop、DAS-Wave、LoopCache、PackLoop。

---

**B. Sparse Fork**

仅在某些位置增加备用候选

Relative throughput: 35%Root

<icon name="arrow-down" color="secondary"/>
<grid columns={2} gap={3}>
<grid-item>

A

</grid-item>
<grid-item>

B

</grid-item>
</grid>

LoopSpec。

---

**C. General Candidate Tree**

同一个 Prefix 有多个候选，后续还可以继续扩展

Relative throughput: 35%Root

<icon name="arrow-down" color="secondary"/>
<grid columns={2} gap={2}>
<grid-item>

A

<icon name="arrow-down" color="secondary"/>
<grid columns={2} gap={1}>
<grid-item>
C
</grid-item>
<grid-item>
D
</grid-item>
</grid>
</grid-item>
<grid-item>

B

<icon name="arrow-down" color="secondary"/>

E

</grid-item>
</grid>

LoopAhead、LoopFill。

---

**D. Forest of Chains**

多个独立候选链，但不进行一般化的树合并

<grid columns={2} gap={2}>
<grid-item>

Chain 1

Root → A → B

</grid-item>
<grid-item>

Chain 2

Root → X → Y

</grid-item>
</grid>

LoopSkim。

这里的分类揭示了一个重要事实：

**拥有多个 Token Position，并不意味着拥有多分支 Tree。**

比如：

- DAS-Wave 的窗口宽度 24，不代表它有 24 个兄弟候选。
- CopyLoop 一次复制 8 个 Token，不代表它有 8 个分支。
- PackLoop 一个 Row 有 8 个 Cell，也不代表它有 8 个候选 Token。
- LoopSkim 有两条 Draft Chain，也不等于它有一棵可以任意扩展的树。

必须区分：

\[
\text{Position Width}\neq\text{Branching Width}
\]

这是阅读这类论文时最重要的概念之一。

### 4.2 Verification：每篇论文在树的什么位置做判断？

| 论文 | 中间检查 | 最终提交 | 错误处理 |
|---|---|---|---|
| LoopSpec | 无（仅在 \(d_2\) 生成备用候选） | Full-depth | Cascade Fallback |
| WaveFront | 无 | Full-depth | Flush 后续 |
| CopyLoop | Shallow Screening | Full-depth | Replace |
| LoopAhead | Intermediate Feedback | Full-depth | Suspend / Resume / Prune |
| LoopFill | Shallow Weight Update | Full-depth | Top-N Prune |
| LoopSkim | 多个 Loop 深度 | Full-depth | Replace / Restart |
| DAS-Wave | 无中间 Target Check | 独立 Full-depth | 丢弃错误后缀 |
| LoopCache | Intermediate Logit Gap | Exact KV Branch | 更新 Draft、Prune Descendants |
| PackLoop | Per-loop Screening | Full-depth | Replace / Discard Cells |

这一表格尤其值得注意。

LoopFill 与 LoopSkim 虽然都有中间判断，但两者判断的语义不一样：

- LoopFill：中间预测用于调整候选权重和计算预算。
- LoopSkim：中间预测直接对在途 Token 进行一致性检查，纠正第一个冲突位置。

LoopAhead 也有中间反馈，但它主要控制执行资格，并不把每次反馈都视为最终正确性判定。

---

## 五、真正值得研究的四个 Tree 优化方向

分析完这些工作，我认为可以把未来研究机会归纳成四个方向。

### 方向 A：Tree Construction —— 怎样生成更好的树？

代表：LoopAhead、LoopFill。

已有方法：

- LoopAhead：训练 LAD 产生多 Token 候选。
- LoopFill：结合上下文 Suffix 和浅层模型预测。

尚有机会的地方：

1. 不同 Request 是否应该使用不同 Draft Source？
2. 一个 Request 是否需要多个不同类型的候选链？
3. 不同候选来源之间如何共享公共 Prefix？
4. 是否可以根据上下文重复程度动态决定 Tree 的宽度和深度？

尤其是多请求情况下，不同 Request 的 Draft 来源质量差异可能很大。

### 方向 B：Tree Pruning —— 怎样判断节点应该继续计算？

代表：LoopAhead、LoopFill、LoopSkim、LoopCache。

现有方法分别是：

- LoopAhead：Intermediate Feedback 控制 Suspend / Resume。
- LoopFill：Path Score + Top-N。
- LoopSkim：多深度 Readout 纠错。
- LoopCache：Logit Gap 决定是否替换当前 Draft。

它们其实在优化不同的问题。

我认为一个有潜力的研究问题是：

\[
\text{Expected Utility}(v)
=
\frac{
P(v\text{最终被采用})\times
\text{可复用计算量}
}{
\text{未来计算成本}+\text{状态成本}
}
\]

也就是说，不应该只根据 Token Probability 或 Path Score 判断一个节点是否值得保留。

还要考虑：

- 已经完成多少 Loop。
- 还需要多少 Loop。
- 如果它被接受，可以复用多少计算。
- 它的 KV 状态有多昂贵。
- 它是否能与其他节点形成高效 Batch。

这比单纯 Top-N 剪枝更接近真正的 Serving 优化。

### 方向 C：Tree Execution —— 怎样执行一棵树？

代表：WaveFront、DAS-Wave、PackLoop、LoopCache。

现有工作的不同之处：

- WaveFront：按 Loop 深度组织线性链。
- DAS-Wave：多个位置并行 Refinement。
- PackLoop：按 KV Row 组织多个位置。
- LoopCache：按 KV Cache 周期组织执行。

这里有一个值得注意的研究空白：

**逻辑树上的节点相互依赖，但物理执行时，未必应该按照树的拓扑顺序组织 Batch。**

例如：

```text
Tree A: Root → A1 → A2
                  ↘ A3

Tree B: Root → B1 → B2
                  ↘ B3
```

A1 和 B1 可能有不同的 Loop 进度，但可以放在同一个 GPU Batch。

甚至 A2、B3 也可能因为 KV 状态和执行深度兼容，而应该一起执行。

因此，我们可以把执行问题写成：

\[
\max_{\mathcal B}
\quad
\frac{\text{Expected Useful Progress}(\mathcal B)}
{\text{GPU Cost}(\mathcal B)}
\]

其中 \(\mathcal B\) 是从多个 Request 的多个 Tree 中选择出的执行节点集合。

这才是从 Tree 走向 Serving 的关键。

### 方向 D：Tree State Reuse —— 如何避免重复计算？

代表：LoopSpec、LoopAhead、LoopFill、LoopCache。

目前有几种状态复用方式：

| 论文 | 复用方式 |
|---|---|
| LoopSpec | 接受备用分支时保留其已完成 Loop |
| LoopAhead | 暂停时保留 Hidden/KV/Loop Progress |
| LoopFill | Root Promotion 保留已完成状态及后代 |
| LoopCache | Spec/KV Branch 对齐时合并计算 |
| DAS-Wave | 保留 Carried Latent States |
| PackLoop | Ready Cells 在各 Loop 间传递 |

我认为这里还可以进一步抽象成：

\[
\text{Reusable State}
=
(\text{Prefix Identity},\text{Loop Depth},\text{KV Version})
\]

只有这三个维度兼容，节点之间的计算状态才真正可以复用。

这对于我们考虑不同 Request、不同 Loop Depth 的联合调度非常重要。

---

## 六、我的最终判断：这些论文真正形成了什么研究版图？

我把它们重新按照对 Speculative Tree 的贡献排序：

**Loop Speculative Tree Research Map**

<badge color="success">Tree Construction</badge>
**LoopAhead / LoopFill**

多来源、多分支、候选合并、Tree Expansion。

---

<badge color="info">Tree Recovery</badge>
**LoopSpec / LoopSkim / CopyLoop / LoopCache**

备用候选、多深度纠错、动态替换、错误路径回收。

---

<badge color="info">Node Quality</badge>
**DAS / DAS-Wave**

Prefix 信息质量、浅层预测质量、并行候选 Refinement。

---

<badge color="info">Tree Execution</badge>
**WaveFront / PackLoop / LoopCache**

不同节点的 Loop 调度、KV 访问和 GPU 物理布局。

---

<badge color="success">Tree State Management</badge>
**LoopAhead / LoopFill / LoopSpec**

节点状态保存、分支恢复、Root Promotion、计算复用。

### 对我们自己的研究，我建议特别关注三个尚未被充分统一的问题

**第一：一个 Batch 内不同 Request 的 Tree 如何联合剪枝？**

LoopFill 的 Top-N 是 per-request 的，LoopAhead 也有节点执行预算，但没有把多个 Request 的 Tree 作为统一的全局优化对象。

这和我们之前提出的 Global Speculation Forest 直接相关。

**第二：Tree 的逻辑结构与物理执行成本如何统一建模？**

一个候选 Token 的价值不应该只由它的概率决定。

还应该由它的 Loop 进度、KV 状态、可复用程度、与其他请求的执行兼容性决定。

PackLoop 已经证明物理布局会显著影响收益，但它主要优化线性候选链和 Row Packing。

**第三：是否应该保留所有可能的分支？**

我认为不应该。

我们最终要最大化的不是 Tree 的宽度，也不是平均接受长度，而是：

\[
\boxed{
\max
\frac{
\text{Committed Correct Tokens}
}{
\text{GPU Execution Time}
}
}
\]

尤其在高负载下，保留一个已经计算了很多 Loop、KV 状态又能被高效复用的节点，可能比保留一个概率更高、但需要从头计算的节点更划算。

---

**最重要的结论：**

从 Tree 视角看，LoopAhead 和 LoopFill 解决的是「如何构造和管理更丰富的候选空间」；LoopSkim 和 LoopCache 解决的是「如何及时纠正错误路径」；DAS 解决的是「如何提高每个候选节点的质量」；PackLoop 和 WaveFront 解决的是「如何高效执行这些节点」。

而目前最值得探索的结合点，是把这些工作统一起来：

**面向高并发 Serving 的、感知 Loop Progress 和 KV State 的 Multi-Request Speculative Tree Scheduling。**

它不是简单地把多棵 Tree 拼在一起，而是联合决定哪些节点应该存在、哪些节点应该继续计算，以及哪些节点应该一起进入 GPU。

这也是我认为最有可能从已有单请求 Speculative Decoding 工作中，进一步做出系统级贡献的方向。<MemoryCite />

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>和普通AR的spec工作相比，Loop的一次verify相对来说比较昂贵（需要跑完所有的Loop层），因为Verify和Draft是组批绑定的，这从某种意义上来说也是Loop AR的一个优化点。但是一旦draft没能命中，像Wavefront这类工作就会失去整条验证链，像LoopFill这种工作，我们计算整个draft树，最后只有一条路径是有效计算路径。能不能从这个角度思考一下怎么做</strong></p></td></tr></tbody></table>

我认为这里找到了一个比单纯研究 Draft Tree 宽度更有价值的切入点：

**Loop Speculative Decoding 的核心问题，可能不是如何产生更多正确的 Draft，而是如何避免把大量昂贵的 Loop 计算投入到最终不会被接受的路径上。**

我想把这个问题称为：

**Rollback-Aware Speculative Execution（回滚感知的投机执行）**。

它和我们之前讨论的 Global Speculation Forest 有联系，但关注点更底层：不是只决定保留哪些候选，而是决定每个候选应该被计算到第几个 Loop，以及应该为哪些候选保留可恢复的计算状态。

## 一、先重新定义问题：我们浪费的究竟是什么？

先把普通 AR Spec、WaveFront 和 LoopFill 放在一起。

### 1. 普通 AR Speculative Decoding

普通 AR 中：

- Draft Model 产生多个 Token。
- Target Model 一次性验证整个 Draft Block。
- Target Model 的验证成本基本上是一轮完整模型前向。
- 即使后面几个 Token 被拒绝，已经完成的 Target Verification 也不会因此需要重新执行。

它也有无效计算，但 Target Verification 的成本不会随着每个 Draft Token 都独立增加一次完整模型前向。

### 2. WaveFront：错误导致整条后续计算链失效

假设有四个 Token：

**WaveFront：单路径**

{#each ["A","B","C","D"] as x}

**{x}**

{/each}

A 被拒绝，目标模型实际输出 X。

**X**

{#each ["B","C","D"] as x}

{x}

<icon name="x" color="danger"/>

{/each}

*后面的 B、C、D 都依赖错误的 A，因此不能继续使用。*

WaveFront 的问题是：一个早期位置预测错误，会使后面所有依赖它的计算失效。

设第 \(j\) 个位置出错，后面已经完成的 Loop 工作都可能浪费：

\[
W_{\mathrm{WF}}(j)
=
\sum_{i=j+1}^{K} r_i
\]

其中 \(r_i\) 是后续位置已经执行的 Loop 数量。

### 3. LoopFill：降低路径失效概率，但为大量备选路径付费

**LoopFill：多分支**

Relative throughput: 30%Root

<icon name="arrow-down" color="secondary"/>
<grid columns={3} gap={2}>
<grid-item>

**A**

分支 1

<icon name="arrow-down" color="secondary"/>

C → E

</grid-item>
<grid-item>

**B**

分支 2

<icon name="arrow-down" color="secondary"/>

D → F

</grid-item>
<grid-item>

**X**

分支 3

<icon name="arrow-down" color="secondary"/>

G → H

</grid-item>
</grid>

*最终目标模型选择 B，只有 B → D → F 对应的计算状态可以沿着正确前缀继续复用。*

LoopFill 确实降低了正确路径不在候选集合中的概率。

但它也明确指出，每个 Draft Node 都会占据批处理中的计算 Row；它通过每轮 Top-N 选择和浅层预测剪枝控制计算量。最终 Root 完成全部 Loop 后，只保留匹配分支及其计算状态。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://borowiecki.dev/pdf/2611.19649)

所以，LoopFill 仍然存在一个根本问题：

**我们提前计算了很多可能的未来，但只有最终被选中的路径可以持续复用。**

---

## 二、我认为真正应该优化的是：错误路径上的计算投入

把这两个问题统一起来：

- WaveFront：分支太少，错误后丢失大量后续计算。
- LoopFill：分支较多，为了避免错误而投入了大量备选路径计算。

这实际上是一个典型的风险与成本权衡。

我们不应该只问：

> 这棵树应该保留多少个节点？

而应该问：

> 每个节点在最终被确认之前，值得投入多少 Loop 计算？

这是一个不同的优化问题。

我建议引入两个概念：

1. **Primary Branch：主路径。** 当前认为最有可能被接受的路径，允许获得较多计算进度。
2. **Shadow Branch：影子路径。** 暂时不确定是否会被接受，但保留少量已经完成的 Loop 状态，等待后续是否有机会晋升。

核心思想是：

**不要让所有分支都跑完全部 Loop，也不要只让一条分支一路跑到底。让不同分支拥有不同的计算深度。**

## 三、具体设计：Rollback-Aware Progressive Speculation

我建议把算法分成四个部分。

### 3.1 第一层：Rollback-Risk-Aware Branching

不是每个 Token Position 都需要相同的分支宽度。

考虑两种情况：

**情况 A：早期位置发生错误**

Relative throughput: 40%Root

<icon name="arrow-down" color="secondary"/>
Relative throughput: 40%
**A（错误）**

<icon name="arrow-down" color="danger"/>
Relative throughput: 80%
B → C → D → E

全部失效

---

**情况 B：后期位置发生错误**

Relative throughput: 40%Root → A → B

<icon name="arrow-down" color="secondary"/>
Relative throughput: 40%
**C（错误）**

<icon name="arrow-down" color="danger"/>
Relative throughput: 55%
D → E

只有短后缀失效

显然，早期 Token 的错误具有更大的 Rollback Amplification。

因此，我们不应该均匀分配 Tree Width。

对于位置 \(i\)，定义：

- \(p_i\)：当前主路径候选被 Full-depth 接受的概率。
- \(q_i\)：主路径失败后，备用候选覆盖正确 Token 的条件概率。
- \(W_i\)：该位置错误时，后续已经投入的计算成本。
- \(C_i^{backup}\)：建立和推进备用分支的成本。

那么是否应该增加备用分支，可以由下面的条件决定：

\[
\boxed{
(1-p_i)q_i W_i>C_i^{backup}
}
\]

这意味着：

- 早期位置：\(W_i\) 大，值得投入更多备用计算。
- 后期位置：\(W_i\) 小，可以保持单分支。
- 高置信度位置：\(1-p_i\) 小，不需要额外分支。
- 多来源预测不一致的位置：应该考虑增加备用分支。

这实际上产生了一种新的 Tree Topology：

**Rollback-aware Tree：根据错误传播成本决定在哪里分叉，而不是固定每个节点的分支宽度。**

例如：

```text
                    Root
                   /    \
              Primary   Backup
                 |        |
                 A        X
                 |        |
                 B        Y
                / \
               C   D
               |
               E
```

这里 Root 处有备用分支，因为它后面的计算量很大；到了 B，是否继续分叉则根据当前风险决定。

### 3.2 第二层：Primary / Shadow 的不同计算深度

这是整个方法最重要的机制。

我建议每个候选分支具有三种状态：

| 状态 | 计算策略 | 目的 |
|---|---|---|
| Active | 持续向更深 Loop 推进 | 保证主路径的提前计算 |
| Shadow | 只推进到指定 Checkpoint | 保留备用路径的可恢复状态 |
| Dormant | 只保存候选 Token 和必要元数据 | 避免无价值的 GPU 计算 |

举个具体例子。

假设：

\[
T=4
\]

当前 Root 的正确输出还没有确定，有三个候选子节点 A、B、C。

我们分配：

**Progressive Branch Execution**

不同分支获得不同的 Loop 计算预算

{#each [{name:"A · Primary",n:3,c:"rgba(50,120,210,0.18)"},{name:"B · Shadow",n:2,c:"rgba(38,145,100,0.18)"},{name:"C · Shadow",n:1,c:"rgba(210,155,50,0.18)"}] as r}

**{r.name}** |
{r.n}/4 Loops

{#each [1,2,3,4] as j}

{j<=r.n?`L${j}`:"—"}

{/each}

{/each}

*示例进度分配，不代表固定的最优参数。*

当 Root 完成 Full-depth Verification：

假设目标模型选择了 B。

那么：

- A 的三个 Loop 状态被丢弃。
- B 已经完成两个 Loop，直接从 L3 继续。
- C 的一个 Loop 状态被丢弃。
- 如果目标输出了一个 Tree 中不存在的 Token D，则创建 D，从正确 Prefix 重新计算。

这样就避免了对所有备选分支都执行完整的四轮 Loop。

与 LoopFill 的区别在于：我们不是只决定哪些节点进入 Top-N，而是进一步决定**每个节点可以获得多少计算进度**。

注意：LoopFill 已经有逐 Loop 的 Top-N 选择和浅层剪枝，所以仅仅提出动态节点预算不够构成新贡献。这里需要证明分支级异构 Loop 进度和回滚收益模型带来了额外收益。

### 3.3 第三层：Multi-depth Branch Feedback

这部分可以借鉴 LoopSkim 和 LoopAhead，但需要改变使用方式。

LoopSkim 的重要观察是：Loop Transformer 每个深度都有 Readout，因此不必等到 Full-depth 才开始发现错误。它可以在中间深度替换第一个不一致的 Draft Token，且通过 Fixed Gumbel Draws 保证最终采样正确性。[LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://borowiecki.dev/pdf/2611.19896)

LoopAhead 则已经有 Suspend / Resume：中间反馈发现冲突后暂停分支，保存 Hidden State、KV 和已完成的 Loop 深度，之后满足条件可以恢复。[LoopAhead: Speculating Ahead for Faster Decoding in Loop...](https://bytez.com/docs/arxiv/2610.21594/paper)

我们可以把两者用于统一的分支管理：

每个 Loop 深度 \(r\) 都更新：

\[
s_v^{(r)}
=
P(v\text{最终被接受}\mid \mathcal F_r)
\]

其中 \(\mathcal F_r\) 是目前为止获得的所有信息，包括：

- 不同 Loop 深度的预测是否一致。
- Shallow Logit Margin。
- Suffix Frequency。
- 不同 Draft Source 是否一致。
- 过去类似候选的实际接受率。

然后根据 \(s_v^{(r)}\) 决定：

- Continue：继续计算。
- Suspend：保留状态，暂停计算。
- Resume：重新获得计算预算。
- Evict：释放状态和显存。

需要强调：\(s_v^{(r)}\) 是生存概率估计，不是 Full-depth Correctness Certificate。只有 Full-depth 决定最终输出。

### 3.4 第四层：Batch-aware Branch Scheduling

这部分对我们的系统工作特别重要。

LoopFill 的论文已经证明了 Node Budget 与 Serving Batch Size 存在明显的相互影响：Huginn-3.5B 上，N 从 16 增至 64，在 B=1 时速度提升 19.5%，但在 B=16 时端到端吞吐下降 43%。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://borowiecki.dev/pdf/2611.19649)

这说明 Branch 的成本不能简单按照单节点 FLOPs 衡量。

应该考虑：

\[
\Delta C_{\text{batch}}(v,r)
=
C_{\text{batch}}(B_r+1)
-
C_{\text{batch}}(B_r)
\]

即在当前 GPU Batch 中多推进一个节点的实际边际成本。

调度器可以按照下面的指标选择下一个要执行的节点：

\[
Priority(v,r)
=
\frac{
P(v\text{被接受}\mid\mathcal F_r)
\cdot
\Delta V_{\text{reuse}}(v,r)
}{
\Delta C_{\text{batch}}(v,r)
}
\]

其中：

- 分子：继续推进该节点，未来可能获得多少可复用计算。
- 分母：增加一次 Loop 计算实际需要多少 GPU 时间。

这会带来一种很有意思的动态行为：

**不同负载下的执行策略**
<grid columns={2} gap={3}>
<grid-item>
<badge color="success">低负载</badge>
**更积极地投机**

GPU 有空闲容量，可以让多个 Shadow Branch 获得更深的计算进度，提前隐藏后续延迟。

</grid-item>
<grid-item>
<badge color="info">高负载</badge>
**更严格地筛选**

GPU 资源紧张，优先主路径，只给回滚风险较高的位置保留少量 Shadow Branch。

</grid-item>
</grid>

这才真正把 Loop 的投机计算与 Serving 负载联系起来。

---

## 四、这个方法和已有论文的真正区别

我认为必须非常谨慎地判断 Novelty。

| 工作 | 已经做了什么 | 我们还要进一步做什么 |
|---|---|---|
| WaveFront | 单路径异步执行 | 在高回滚风险位置增加 Shadow |
| LoopSpec | 失败时备用候选 | 从单 Token 备用扩展到有计算进度的备用子树 |
| LoopFill | 多来源 Tree、Top-N、路径评分 | 决定每个分支应该推进多少 Loop |
| LoopAhead | 中间反馈、暂停恢复、执行预算 | 根据回滚损失与批次边际成本联合分配预算 |
| LoopSkim | 多深度检查、提前替换 | 把多深度反馈用于分支级状态保存和恢复 |
| PackLoop | Batch Row 成本和动态 Admission | 将 Tree 的分支选择与 Row 成本联合优化 |

特别需要警惕两点：

1. 单纯增加 Suspend / Resume，不够新，LoopAhead 已经做了。
2. 单纯引入多深度 Pruning，不够新，LoopSkim 已经做了。

真正的研究贡献应该是：

**Joint Optimization of Branching, Recurrent Progress, and Rollback Cost。**

也就是联合优化：

\[
\underbrace{\text{Branch Width}}_{\text{保留多少路径}}
+
\underbrace{\text{Loop Progress}}_{\text{每条路径计算多深}}
+
\underbrace{\text{Batch Allocation}}_{\text{消耗多少 GPU 资源}}
\]

并且以减少错误导致的计算损失为明确优化目标。

---

## 五、还有一个更激进的方向：把 Verify 本身变成动态深度

上面的方法主要降低的是错误分支带来的浪费，但它并没有消除每个正式 Token 需要完整 T 个 Loop 的成本。

如果我们允许有限质量损失，还可以进一步做一件事：

**Adaptive Verification Depth。**

例如，某个位置在 Loop 2 时已经表现出很高的预测稳定性：

\[
\arg\max p_2
=
\arg\max p_3
=
\arg\max p_4
\]

而且 Logit Margin 很大。

那么是否可以直接在 Loop 2 或 Loop 3 提前结束这个 Token 的计算？

这会把原来的：

\[
T\text{ Loops per Token}
\]

变成：

\[
T_i\text{ Loops per Token},\quad T_i\leq T
\]

当然，这会改变原始 Full-depth 模型的输出，除非存在严格的稳定性证书。因此需要区分：

- Lossless Mode：Full-depth 决定提交，浅层只决定调度。
- Approximate Mode：满足置信度条件时允许提前提交，接受受控的质量损失。

我认为这两个模式可以共存，但不应该一开始就混在一起。先证明无损模式的资源效率提升，再考虑高负载下的有损早退。

---

## 六、如何验证这条路线？

我建议不要马上实现完整系统。先做一个能够区分机制收益的实验。

### P0：构造可控的错误传播实验

固定：

\[
T=4\text{ 或 }32
\]

人为控制：

- Draft 第一位置的接受率。
- 错误发生的位置。
- 每个位置的候选分支数量。
- 每个分支的 Loop 计算进度。

对比：

1. WaveFront：单链，全深度推进。
2. WaveFront + Shadow：单链加一个浅层备用分支。
3. LoopFill：完整 Tree + 原始 Top-N。
4. LoopFill + Progressive Depth：每个节点分配不同 Loop 预算。
5. RAPS：风险感知分支 + 异构 Loop 进度 + Batch-aware Scheduling。

### P1：验证核心收益

必须记录的指标

| 指标 | 意义 |
|---|---|
| Total Loop Passes | 总计算投入 |
| Wasted Loop Passes | 最终没有被复用的计算 |
| Recovered Loop Passes | 通过备用分支挽回的计算 |
| Useful Work Ratio | 有效计算占比 |
| Rollback Distance | 错误后需要重新推进的距离 |
| Accepted Tokens / GPU-second | 真正的吞吐效率 |

尤其要关注：

\[
\text{Useful Work Ratio}
=
\frac{\text{最终被接受路径上的可复用计算}}
{\text{全部已执行计算}}
\]

这个指标可以直接回答我们的核心问题：计算出来的东西究竟有多少最后真正有用？

### P2：高负载 Serving

在 SGLang 上测试：

- B=1、4、16、32。
- 不同请求到达率。
- 不同上下文长度。
- 不同模型 Loop 数量。

比较端到端 TPS、P50/P99 Inter-token Latency，以及 GPU 的实际利用率。

重点验证一个假设：

**在高负载下，减少无效分支的计算，是否比增加候选覆盖率更能提高整体吞吐？**

---

## 七、我的最终判断

我觉得这条路线比单纯设计一个更复杂的 Draft Tree 更值得探索。

因为目前的工作已经分别证明：

- 多分支能增加正确路径覆盖率。
- 多深度检查能减少错误路径浪费。
- Suspend/Resume 能保留部分计算状态。
- Row Packing 能降低批量执行成本。

但我们真正想研究的是这些机制之间的统一问题：

**Rollback-Aware Speculative Scheduling**

**Candidate Tree**

多来源候选，动态分支

<icon name="arrow-down" color="secondary"/>

**Risk Estimator**

估计候选生存概率和错误传播成本

<icon name="arrow-down" color="secondary"/>

**Progress Allocator**

决定每个分支推进多少 Loop，保留哪些 Shadow State

<icon name="arrow-down" color="secondary"/>

**Batch-aware Scheduler**

考虑其他 Request 的竞争和 GPU Row 边际成本

<icon name="arrow-down" color="secondary"/>

**Full-depth Commit / Branch Recovery**

提交正确 Token，复用获胜路径，回收无效状态

我尤其看好其中一个更明确的研究假设：

**错误传播越严重的位置，越值得花费计算保留备用分支；而备用分支的计算深度应该与其被接受的概率、可挽回的回滚成本，以及当前 GPU 的边际计算成本共同决定。**

这比「扩大 Draft Tree」有更清晰的优化目标。

我建议下一步先实现一个非常小的原型：WaveFront 主路径 + 每个高风险位置一个 Shadow Branch + 可配置的 Shadow Loop Depth。先不引入复杂 Tree，也不做训练。

只要这个实验能够证明：在相同总 Loop 计算预算下，Shadow 机制显著减少错误后的重算，并提高最终可提交 Token/GPU-second，我们就有理由进一步发展成完整的 Tree Scheduling 工作。反之，如果 Shadow 的状态保存和批处理开销抵消了回滚收益，就应该及时停止这条路线。

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>首先，我要搭一个baseline架构。你看一下这些论文，有开源的分析一下代码，看看我怎么在一个统一的推理平台下搭建出不同算法的测试框架</strong></p></td></tr></tbody></table>

# Loop Transformer Speculative Decoding：统一推理平台与 Baseline 建设方案

我建议这项工作不要从「把每篇论文的代码分别跑起来」开始，而是先搭建一个统一的 Loop Inference Runtime，再把不同论文的算法实现成可插拔的 Speculation Policy。

原因是：这些论文虽然使用不同的投机算法，但底层有大量共同操作：

- Loop 模型的重复计算。
- 不同深度的 Readout。
- 多个 Token Position 的并行执行。
- Draft Tree / Chain 的维护。
- Full-depth Verification。
- KV Cache 和 Hidden State 的保存、恢复与淘汰。
- 多请求 Continuous Batching。

如果每篇论文都单独实现模型推理、KV 管理和调度，最后不仅无法公平比较，还会产生大量重复工程。

我建议最终形成：

**Unified Loop Speculative Inference Platform**

**Workload & Request Manager**

Arrival / Prefill / Decode / Sampling

<icon name="arrow-down" color="secondary"/>

**Speculation Policy Interface**

WaveFront · LoopSpec · CopyLoop · LoopFill · LoopSkim · LoopCache · PackLoop

<icon name="arrow-down" color="secondary"/>

**Unified Speculative Runtime**

Tree / Chain · Verification · Rollback · State Reuse · Admission

<icon name="arrow-down" color="secondary"/>

**Loop Model Execution Engine**

Recurrent Forward · Intermediate Readout · KV Cache · Batch Execution

<icon name="arrow-down" color="secondary"/>

**GPU Backend**

PyTorch / Triton / CUDA Graph / Attention Kernels

---

**Unified Profiler & Benchmark**

Loop Passes · Useful Work · KV Traffic · TPS · TPOT · Goodput

我倾向于以 SGLang 为长期 Serving 基础，但第一阶段不应该急着把所有算法都塞进 SGLang。先用一个轻量的独立 Runtime，把单请求算法语义和正确性验证清楚，再接入 SGLang 的调度和资源管理。

这也符合我们已经确定的研究路线：先统一基线，再研究多请求 Global Speculation Forest 和 Rollback-Aware Scheduling。

## 1. 开源代码调研结果

截至 2026-11-29，我找到四个可以核验的公开代码仓库。它们的工程价值并不相同。

**1. LoopSpec** | <badge color="success">完整公开实现</badge>

KAIST FlexML Lab · SGLang Integration

[GitHub: kaist-flexml-lab/loopspec](https://github.com/kaist-flexml-lab/loopspec)

- 有完整的模型加载、推理 Server、CUDA Graph、Pipeline Executor、KV 状态管理。
- 通过 SGLang HTTP Server 提供服务。
- 支持 Ouro 和 Raven 系列。
- 有 AR、单 Proposal、双 Proposal 的对照实验。
- 使用固定依赖版本，方便复现。

最值得借鉴：ModelRunner、PipelineExecutor、RecurrentRequest、State Pool。

---

**2. WaveFront** | <badge color="success">完整公开实现</badge>

Standalone PyTorch / CUDA Research Runtime

[GitHub: summerbro-hhj/wavefront-decoding](https://github.com/summerbro-hhj/wavefront-decoding)

- 使用 `RecursiveBlocks` 统一 Ouro、Huginn、Parcae 的模型执行接口。
- 有独立的 WFD Scheduler 和 AR Baseline。
- 有 Batch Scheduler、Acceptance Emulation、CUDA Graph 实验。
- 提供 WFD 和 Draft-then-Verify 两种调度器。

最值得借鉴：模型执行抽象、Scheduler、Acceptance-controlled 实验。

---

**3. CopyLoop** | <badge color="success">公开代码</badge>

Dualverse AI · Apache-2.0

[GitHub: dualverse-ai/copyloop](https://github.com/dualverse-ai/copyloop)

- 基于 LoopSpec 和 SGLang 的 recurrent-serving backend。
- 提供 Context Suffix Lookup、Chain Pipeline、Shallow Truncation。
- 有四套不同模型配置的 Backend Snapshot。
- 有独立的数据准备、生成、评分、结果汇总工具。

最值得借鉴：Suffix Lookup、Chain Pipeline、模型与算法解耦的尝试。

---

**4. LoopCache** | <badge color="success">公开代码</badge>

Standalone PyTorch + Triton Runtime · MIT

[GitHub: zZzZ9zZ9/LoopCache](https://github.com/zZzZ9zZ9/LoopCache)

- 独立实现 Ouro、Huginn、Raven 模型适配。
- 有 Dynamic Decoder 和 Cyclic Decoder。
- 有自定义 Triton Attention、KV Scatter、Cyclic Scheduling。
- 支持固定 Batch、CUDA Graph、部分多 GPU 内存放置。

最值得借鉴：Loop State、KV Layout、Dynamic/Cyclic Execution。

另外五项工作目前没有找到可核验的作者公开实现：

| 工作 | 代码状态 | 我的建议 |
|---|---|---|
| LoopAhead | 未找到官方实现 | 按论文实现 LAD + Tree |
| LoopFill | 未找到官方实现 | 自行实现 Suffix Tree + Shallow Expansion |
| LoopSkim | 未找到官方实现 | 在 Chain Runtime 上实现 Multi-depth Verification |
| DAS / DAS-Wave | 未找到官方实现 | 自行实现 Mature-V 和 Parallel Refinement |
| PackLoop | 未找到官方实现 | 在 Serving Scheduler 中实现 Row Packing |

这里的「未找到」不等于作者明确声明不开放，而是目前没有能够核验的官方代码仓库。

---

## 2. 四个开源项目的代码架构分析

我重点看了实际入口文件、调度器、模型接口和执行逻辑，而不是只看 README。

### 2.1 LoopSpec：最好的 Serving 基础，但不能直接作为高并发 Spec Runtime

LoopSpec 的代码组织值得仔细学习。

它实际上把逻辑 Pipeline 和 GPU 执行分开了。

**LoopSpec 的核心调用链**

`server/loopspec_scheduler.py`

接收请求、管理输出、调度循环

<icon name="arrow-down" color="secondary"/>

`loopspec/pipeline.py`

PipelineLane、PipelineSchedule、分支创建与淘汰

<icon name="arrow-down" color="secondary"/>

`loopspec/executor.py`

LosslessLoopSpecExecutor、GPU State Slot、批量执行

<icon name="arrow-down" color="secondary"/>

`loopspec/request.py`

RecurrentRequest、KV Timeline、Branch Retention

*这是根据实际源代码整理的模块关系。[raw.githubusercontent.com](https://raw.githubusercontent.com/kaist-flexml-lab/loopspec/main/sglang_recurrent/loopspec/pipeline.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/dualverse-ai/copyloop/main/src/copyloop/_backends/ouro14/sglang_recurrent/loopspec/executor.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/kaist-flexml-lab/loopspec/main/sglang_recurrent/server/loopspec_runner.py)*

我认为有三个非常值得直接借鉴的设计。

**第一，逻辑分支 ID 和物理 GPU State Slot 分离。**

`pipeline.py` 负责维护逻辑上的父子关系：

```python
parents: dict[int, int | None]
```

`executor.py` 另外维护：

```python
class _StateSlotPool:
    def acquire(self): ...
    def retain(self, slots): ...
```

也就是说：

- Branch ID 负责表示 Tree 的逻辑结构。
- State Slot 负责找到 GPU 上的 Hidden State。
- KV Timeline 由 `RecurrentRequest` 负责。

这个设计非常适合我们未来做 Global Speculation Forest。

**第二，PipelineSchedule 预先计算执行容量。**

它把：

- 总循环深度 S。
- 每轮推进的步长 K。
- 第二 Proposal 的深度 X。

转化成：

- `row_birth_sizes`
- `max_rows`
- `request_pool_capacity`
- `role_batch_sizes`

这意味着它在模型执行之前就知道大致需要多少 State Slot 和 CUDA Graph Batch Size。

对于树形算法，这个思想非常重要：不能等到 Tree 扩张以后再临时分配大量 GPU 内存。

**第三，Pipeline 和 Executor 分离。**

`continue_pipelined` 决定哪些 Lane 继续、创建哪些子节点、什么时候提交。

`LosslessLoopSpecExecutor.forward` 负责：

1. Pre。
2. Core 循环。
3. Post Readout。
4. 采样和预测。
5. GPU State 更新。

这种分工是我们统一平台应该采用的结构。

[raw.githubusercontent.com](https://raw.githubusercontent.com/kaist-flexml-lab/loopspec/main/sglang_recurrent/loopspec/pipeline.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/dualverse-ai/copyloop/main/src/copyloop/_backends/ouro14/sglang_recurrent/loopspec/executor.py)

<badge color="warning">非常重要的限制</badge>

我发现 LoopSpec 的官方 Speculative Server 目前并不是高并发 Serving Runtime。

它的 CLI 明确限制：

- `--loopspec` 模式下 `max_running_requests` 必须为 1。
- TP、PP、DP、EP、Attention CP 等并行规模必须全部为 1。
- 需要 Triton Attention。
- 禁止 SGLang 自带的 Speculative Decoding。
- 禁用 SGLang Overlap Schedule。

而且 `loopspec_scheduler.py` 的请求处理循环是一个请求运行完成后，才读取下一个请求。Batch 输入也只是逐个请求处理，并不是 GPU Batch。[raw.githubusercontent.com](https://raw.githubusercontent.com/kaist-flexml-lab/loopspec/main/sglang_recurrent/server/cli.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/kaist-flexml-lab/loopspec/main/sglang_recurrent/server/loopspec_scheduler.py)

更容易误解的是：`loopspec_runner.py` 会把内部 `max_running_requests` 调大，用来容纳一条请求产生的多个投机 Lane。这是内部 Branch Capacity，不是外部 Request Concurrency。[raw.githubusercontent.com](https://raw.githubusercontent.com/kaist-flexml-lab/loopspec/main/sglang_recurrent/server/loopspec_runner.py)

因此我的判断是：

**LoopSpec 的 ModelRunner、KV 管理、CUDA Graph 和 Pipeline Executor 值得借鉴，但它的 Speculative Scheduler 不能直接作为我们高并发系统的基础。**

它的普通 AR Baseline 则走 `LoopedRecurrentServingModel` 和 SGLang 标准 Scheduler，可以作为多请求 Serving 的起点。

### 2.2 WaveFront：最值得借鉴的算法执行抽象

WaveFront 的工程结构反而比 LoopSpec 更简单。

它的核心接口是 `RecursiveBlocks`。

它把模型执行抽象为：

```python
blocks.prefill(...)
blocks.prelude_union(...)
blocks.advance_union(...)
blocks.coda_argmax_union(...)
```

这里：

- Prelude：初始化 Token 的执行状态。
- Advance：执行一次 Recurrent Step。
- Coda：Readout / LM Head。

因此，Scheduler 不需要知道 Ouro 和 Huginn 的内部模型结构。

模型只要实现相同接口，就能运行不同的调度算法。

实际入口 `experiments/exp2_spec_bench/run.py` 注册了：

- `OuroBlocks`
- `ParcaeBlocks`
- `HuginnBlocks`

而 `SsdPolicy` 只需要提供 `T_total`、`T_draft` 和 Sampling Mode。[raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/experiments/exp2_spec_bench/run.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/src/decoding/policy.py)

另外，`scheduler_batch.py` 值得重点参考。

它实现了：

- AR Batch。
- WaveFront Batch。
- Draft-then-Verify Batch。
- 多请求 Acceptance Emulation。

尤其是 Acceptance Emulation：

它可以不依赖真实模型预测是否接受，而是人为控制每个请求的接受概率 \(\alpha\)，同时执行真实的 P/R/C 计算、KV 写入和 Rollback。

这对于我们研究「错误发生位置、错误概率、Rollback Cost」非常有用。[raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/experiments/exp4_emu/run.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/src/decoding/scheduler_batch.py)

不过也有一个限制：

它的 Batch 是 Fixed Batch。请求完成后不会立即补入新请求，而是留在 Batch 中空闲，直到所有请求完成。

所以它能做静态 Batch 实验，但不是 Continuous Batching Serving。[raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/src/decoding/scheduler_batch.py)

另一个很重要的细节是，WaveFront 的实验代码已经专门记录了 BF16 下不同 Batch Shape 导致的数值漂移。即使算法在数学上无损，AR 和 Speculative 的 Token 序列也可能因为底层数值差异而不完全相同。[raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/src/decoding/benchmark.py)

**我的建议：把 WaveFront 的 `RecursiveBlocks` 和 `scheduler_batch.py` 作为统一算法执行接口的参考实现。**

### 2.3 CopyLoop：最适合借鉴 Chain / Suffix 模块

CopyLoop 的代码有一个值得注意的特点：

它没有重新发明完整 Serving Engine，而是将原先的 LoopSpec Recurrent Serving Backend 提取成可安装的包。

其内部保留四套 Backend：

| Backend | 模型 |
|---|---|
| Ouro14 | Ouro-1.4B、Raven-TinyLlama |
| Ouro26 | Ouro-2.6B |
| Huginn | Huginn-3.5B |
| Thinking | Ouro Thinking 系列 |

作者明确说明，这些 Backend 的 Graph Bucket、Pool Sizing 和 Model Adapter 存在差异，因此暂时没有统一。[raw.githubusercontent.com](https://raw.githubusercontent.com/dualverse-ai/copyloop/main/SOURCE_MAP.md), [copyloop/docs/implementation.md at main · dualverse-ai/copyloop](https://github.com/dualverse-ai/copyloop/blob/main/docs/implementation.md)

我看了两个最重要的代码文件。

**`lookup_chain.py`**

它负责：

- 查找当前 Context 的最长 Suffix。
- 优先选择最近一次匹配。
- 复制后续 Token，生成 Draft Chain。

代码逻辑非常简单：

```python
for width in range(max_width, 0, -1):
    suffix = values[-width:]
    for start in range(len(values) - width - 1, -1, -1):
        if values[start:start + width] == suffix:
            return values[start + width:start + width + limit]
```

**`chain_pipeline.py`**

它负责：

- 将复制出来的 Token 组织成 Chain。
- 根据浅层预测截断错误后缀。
- 同时执行多个 Chain Group。
- 在 Full-depth Verification 后选择正确的后续 Chain。
- 无匹配时重新生成 Chain。

其中 `LOOPSPEC_CHAIN_FLATTEN` 允许把多个 Chain 的 Lane 合并执行，避免逐 Chain 分开运行。[raw.githubusercontent.com](https://raw.githubusercontent.com/dualverse-ai/copyloop/main/src/copyloop/_backends/ouro14/sglang_recurrent/loopspec/lookup_chain.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/dualverse-ai/copyloop/main/src/copyloop/_backends/ouro14/sglang_recurrent/loopspec/chain_pipeline.py)

但是 CopyLoop 的公开版本有几个限制：

- 公开 CLI 只有 AR 和 CopyLoop。
- 历史 WaveFront 和第二深度分支的代码虽然保留，但没有公开实验入口。
- 校准 Sweeps、Adaptive Controller、Ablation 和 Multi-GPU Scheduler 不在公开发布范围。
- 原论文测量环境是 BF16、Triton Attention、CUDA Graph、单个活跃请求。[copyloop/docs/implementation.md at main · dualverse-ai/copyloop](https://github.com/dualverse-ai/copyloop/blob/main/docs/implementation.md), [GitHub](https://github.com/dualverse-ai/copyloop), [copyloop/docs/experiments.md at main · dualverse-ai/copyloop](https://github.com/dualverse-ai/copyloop/blob/main/docs/experiments.md)

因此，不建议直接把 CopyLoop 的四套 Backend 合并进我们的项目。

应该只提取：

`SuffixLookup`、`ChainBuilder`、`ShallowTruncation`、`ChainCommit`。

### 2.4 LoopCache：最值得借鉴的底层执行与 KV 实现

LoopCache 是四个仓库中最值得研究底层代码的一个。

它没有依赖 SGLang，而是自己实现了完整的 Model Adapter 和 Execution Engine。

主要结构：

```text
loopcache/
    model.py
    cache.py
    dynamic.py
    cyclic.py
    runtime.py

    batching/
        model.py
        decoder.py
        dynamic.py

    kernels/
        indexed_attention.py
        shared_attention.py
        cyclic_schedule.py
        dynamic_schedule.py
        shallow_attention.py
```

这里面有几个设计很值得学习。

**Model Adapter**

它把 Ouro 和 Huginn/Raven 的模型结构统一到：

- `initialize_rows`
- `advance_rows`
- `finish_rows`

其中 `advance_rows` 就是推进一次 Loop。

这与 WaveFront 的 `RecursiveBlocks` 是类似的抽象，但它进一步暴露了每个 Token 的 Hidden State、Injected State、KV Slot 和 Recurrence Depth。[raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/loopcache/batching/model.py)

**DynamicDecoder**

它为每个活跃 Token Position 维护：

- Token ID。
- 当前 Loop Depth。
- Hidden State。
- Candidate。
- Prediction Streak。
- 是否有效。

然后根据置信度和预测变化决定是否更新 Draft。[raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/loopcache/dynamic.py)

**CyclicDeviceEngine**

它为不同的候选维护：

- `tokens`
- `valid`
- `fresh`
- `spec_depth`
- `kv_active`
- `merged`
- `candidates`
- `streaks`

同时维护两套 Hidden State：

- `kv_hidden`
- `spec_hidden`

这实际上是把投机状态与精确 KV 执行状态明确分开。[raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/loopcache/cyclic.py)

**Batching**

`BatchModel` 将同一个共享 Core Block 在不同 Loop Depth 上的执行映射到不同 KV Slot。

`CyclicDecoder` 则把这些执行状态组织成固定宽度的 Lane，并通过 CUDA Graph 反复调用 `cycle`。[raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/loopcache/batching/model.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/loopcache/batching/__init__.py)

但它同样不是在线 Serving：

- 输入是一批已经确定的请求。
- 每个请求的生成预算预先给定。
- Batch 完成后统一返回。
- 不提供在线 Request Admission 和 Continuous Batching。

此外，它的多 GPU 主要是按 Layer 放置或 Context Parallel，而不是一个完整的高并发分布式 Serving Scheduler。[raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/README.md), [raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/loopcache/placement.py)

**我的建议：把 LoopCache 的 Model Adapter、State Bank、KV Layout 和 Triton Kernel 作为后续优化参考，而不是直接把它作为整个系统的基座。**

---

## 3. 我建议的统一平台：以 SGLang 为 Serving 外壳，以统一 Loop Runtime 为核心

结合代码情况，我不建议直接 Fork 某一个项目，然后在它上面不断添加算法。

更合理的是吸收三个项目的优点：

- LoopSpec：SGLang 集成、模型加载、CUDA Graph、State Pool。
- WaveFront：模型执行接口、Batch Scheduler、算法与模型解耦。
- LoopCache：Loop State、KV Layout、低层 Attention 和状态调度。

CopyLoop 则提供 Chain 和 Suffix Lookup 的参考实现。

### 3.1 整体架构

**Loop Inference Runtime**

**Layer 1：Serving Frontend**

SGLang HTTP · Tokenizer · Request Lifecycle · Streaming

<icon name="arrow-down" color="secondary"/>

**Layer 2：Request & Speculation Manager**
<grid columns={2} gap={2}>
<grid-item>

**Request Pool**

请求状态、Prefix、完成状态

</grid-item>
<grid-item>

**Speculation Policy**

Draft、Tree、Verification、Pruning

</grid-item>
</grid>

<icon name="arrow-down" color="secondary"/>

**Layer 3：Global Execution Scheduler**
<grid columns={2} gap={2}>
<grid-item>
**Runnable Work Queue**

各请求的待执行节点

</grid-item>
<grid-item>
**Batch Builder**

按执行兼容性组成 Batch

</grid-item>
<grid-item>
**Admission Controller**

计算预算和请求准入

</grid-item>
<grid-item>
**Commit / Rollback**

状态提交和回收

</grid-item>
</grid>

<icon name="arrow-down" color="secondary"/>

**Layer 4：Unified Loop Executor**

<badge color="info">Prelude</badge>
<badge color="info">Recurrent Core</badge>
<badge color="info">Readout / Coda</badge>

统一处理不同 Request、Token Position、Loop Depth 的计算

<icon name="arrow-down" color="secondary"/>

**Layer 5：Model & Memory Backend**

Ouro / Raven / Huginn · KV Pool · State Bank · Attention · CUDA Graph

---

**Cross-cutting：Profiler & Benchmark**

所有层都提供统一的时间、计算量、KV、状态和调度指标。

最重要的是把三个角色分开：

1. Speculation Policy 决定每个请求应该产生什么候选、保留哪些节点。
2. Global Scheduler 决定现在执行哪些节点。
3. Loop Executor 只负责把给定的计算任务真正跑在 GPU 上。

这样 WaveFront、LoopFill、LoopCache 等方法就不需要各自重新实现模型执行。

### 3.2 统一模型执行接口

我建议借鉴 WaveFront 的 `RecursiveBlocks`，但在此基础上进一步标准化。

```python
class LoopModelAdapter:

    def prefill(self, request):
        ...

    def initialize(self, work_items):
        ...

    def recurrent_step(self, work_items, loop_depth):
        ...

    def readout(self, work_items, loop_depth):
        ...

    def finalize(self, work_items):
        ...
```

这里的 `recurrent_step` 是一次完整的 Recurrent Core 执行，而不是 Transformer 内部的一层 Attention。

模型适配器负责：

- Ouro 的 Embedding、24/48 层 Core 和 4 次 Recurrence。
- Huginn/Raven 的 Prelude、Injected State、Core、Coda。
- 不同模型的 KV 组织和位置编码。
- 不同深度的 Readout。

这样上层算法不需要知道模型究竟有多少个 Transformer Layer。

我特别建议保留一个统一的 `WorkItem`：

```python
@dataclass
class WorkItem:
    request_id: int
    node_id: int
    parent_id: int | None

    token_id: int
    position: int
    loop_depth: int

    state_slot: int
    kv_ref: int

    role: str
    priority: float
```

这就是统一调度的基本单位。

例如：

```text
Request A, Node 3, Position 10, Loop 2
Request A, Node 4, Position 11, Loop 1
Request B, Node 8, Position 23, Loop 3
Request C, Node 2, Position  6, Loop 1
```

这些任务可能属于完全不同的请求和投机路径，但它们都可以进入统一的 Work Queue。

至于是否能够放在同一个 GPU Batch，则由 Batch Builder 决定。

**这里要特别注意：共享 Recurrent Weights 不代表所有 WorkItem 都能无条件放在同一个 Attention Batch。** 不同请求、不同 Loop 深度可能具有不同的 KV 读取范围、位置和 Cache Layout。Batch Builder 必须考虑这些兼容条件。

### 3.3 统一 Tree / Chain 数据结构

不要分别给 WaveFront、LoopFill 和 LoopAhead 实现三套完全不同的状态管理。

统一使用：

```python
@dataclass
class SpecNode:
    node_id: int
    parent_id: int | None
    children: list[int]

    token_id: int
    position: int

    source: str
    score: float

    loop_progress: int
    state_slot: int
    kv_ref: int

    status: str
```

其中：

- WaveFront：每个节点最多一个 Child。
- LoopSpec：少数节点可以有两个 Child。
- CopyLoop：一条较长 Chain。
- LoopFill：多个 Child，可以递归扩展。
- LoopAhead：Tree Node 还需要支持 Suspend / Resume。
- LoopSkim：允许一个 Request 有多条独立 Chain。
- PackLoop：节点还要能映射到 Row / Cell。

这样就可以用同一套数据结构表示所有论文。

但我不建议把完整 Hidden State 直接存在 Python Node 对象中。

应该像 LoopSpec 一样：

- Node 保存 GPU State Slot 的索引。
- GPU State Bank 保存实际 Hidden State。
- KV Manager 管理每条路径的 KV 引用。
- Node 只维护逻辑上的父子关系和执行元数据。

### 3.4 把算法拆成可组合的模块

这是统一测试框架最重要的部分。

我建议将算法实现分成五类组件：

| 模块 | 负责什么 | 示例 |
|---|---|---|
| Draft Provider | 产生候选 | Shallow、Suffix、LAD |
| Topology Manager | 维护候选结构 | Chain、Fork、Tree、Forest |
| Verification Policy | 何时检查 | Full-depth、Multi-depth、Feedback |
| Pruning Policy | 如何淘汰或修正 | Flush、Top-N、Truncate、Suspend |
| Execution Policy | 如何组织 GPU 计算 | Wavefront、Block、Cyclic、Row-packed |

但这里有一个原则：

**模块可组合，不代表论文实现可以随意拼接。**

每篇论文必须有一个固定的 `AlgorithmPreset`，忠实实现论文的原始机制。只有另外建立的 Ablation 或新算法才能改变其中的组件。

例如：

**WaveFront Preset**

Shallow Top-1 + Linear Chain + Full-depth Verification + Wavefront Execution

---

**LoopFill Preset**

Suffix + Shallow Top-K + Merged Tree + Path Score + Top-N Pruning + Root Promotion

---

**LoopSkim Preset**

Context Chain + Multi-depth Verification + Fixed Gumbel Sampling + Correction

---

**LoopCache Preset**

Dynamic Draft Updating + Cyclic KV + Separate Verification Branch

---

**PackLoop Preset**

Context/Native Draft + Row Packing + EOQ Admission

这样才能让我们后面做机制消融时有明确的参照。

---

## 四、统一平台下，每篇论文应该怎样实现？

我建议按照它们对 Runtime 的改动程度安排。

| 算法 | 主要实现模块 | 预计实现难度 |
|---|---|---|
| AR | 基础 Model Executor | 低 |
| WaveFront | Chain + Wavefront Scheduler | 低 |
| LoopSpec | Proposal Policy + Bounded Fork | 中 |
| CopyLoop | Suffix Provider + Chain Pipeline | 中 |
| LoopSkim | Multi-depth Verification + Sampler | 中 |
| LoopFill | Multi-source Tree + Top-N Pruning | 高 |
| LoopAhead | Learned Drafter + Suspend/Resume | 高 |
| LoopCache | Dynamic/Cyclic KV Backend | 很高 |
| DAS-Wave | Mature-V Attention + Refinement | 很高 |
| PackLoop | Row-packed Global Scheduler | 高 |

我会将它们分成三个实现层级。

**第一层：基础 Speculative Runtime**

先实现：

- AR
- WaveFront
- LoopSpec
- CopyLoop

这四项可以帮助我们验证：

- 一个 Token 如何进入 Recurrent Pipeline。
- 不同深度的 Token 如何一起执行。
- 备用分支如何创建。
- Suffix Chain 如何提前产生。
- Full-depth Verification 如何提交结果。

**第二层：Tree Runtime**

然后实现：

- LoopFill
- LoopAhead
- LoopSkim

这一层需要解决：

- 多分支 Tree 的内存布局。
- 相同节点合并。
- 不同来源的节点评分。
- 多深度检查。
- Suspend / Resume。
- Root Promotion。

LoopAhead 可以最后实现，因为它需要额外的 LAD 模型或权重，不能仅靠普通的 Shallow Readout 代替。

**第三层：Memory & Serving Optimization**

最后实现：

- DAS-Wave
- LoopCache
- PackLoop

这三项不只是改变候选生成算法，而是改变底层执行和内存访问。

其中：
- DAS-Wave 要改 KV 的信息来源。
- LoopCache 要改 KV 的访问和调度方式。
- PackLoop 要改全局 Batch Admission 和 GPU Row 组织。

这三项应该在统一 Executor 和 Scheduler 已经稳定后再实现。

---

## 五、模型和环境：怎么选第一套 Baseline？

我建议不要一开始支持所有模型。

### 5.1 第一阶段统一使用 Ouro-1.4B

*Illustration unavailable: Ouro 1.4B recurrent transformer model architecture illustration*

**<Entity value="Ouro-1.4B" category="other" disambig="ByteDance recurrent transformer checkpoint"/>**
<badge color="success">推荐作为 P0</badge>

4 次 Recurrence · 24 Core Layers

是 LoopSpec、WaveFront、CopyLoop、LoopCache 均支持的模型，适合统一代码和验证算法语义。

选择它的原因：

1. 四个开源项目都有相关模型支持。
2. Recurrence Depth 只有 4，容易逐步检查计算状态。
3. 24 个 Core Layers 足以观察完整 Loop 计算的成本。
4. 可以在单 GPU 上完成最初的调试。

之后再增加：

*Illustration unavailable: Huginn 3.5B recurrent language model architecture diagram*

**<Entity value="Huginn-3.5B" category="other" disambig="Recurrent language model checkpoint"/>**

32 次 Recurrence · 4 Core Layers

用于检验长循环深度下的 Pipeline、KV 管理和 Rollback 开销。WaveFront、CopyLoop 和 LoopCache 有相应支持。

需要说明：Huginn 并不是所有开源实现的共同模型。LoopSpec 的官方模型列表主要是 Ouro 和 Raven。因此第一轮的跨论文统一对比应该使用 Ouro，之后再扩展 32-depth 模型适配。

模型结构参数可在 LoopCache 的模型注册和 CopyLoop 的支持列表中交叉核对。[raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/experiments/exp2_spec_bench/run.py), [GitHub](https://github.com/dualverse-ai/copyloop), [raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/loopcache/config.py), [GitHub - kaist-flexml-lab/loopspec: Pipelined Self-Speculative Decoding for Looped Transformer](https://github.com/kaist-flexml-lab/loopspec)

### 5.2 环境不要强行合并

我不建议把四个仓库装进同一个 Python 环境。

目前它们的依赖存在明显差异：

| 项目 | 关键依赖 |
|---|---|
| LoopSpec | Python 3.11、SGLang 0.5.14、Torch 2.11.0、Transformers 5.8.1、FlashInfer CUDA 13 |
| WaveFront | Python 3.11、Transformers 4.57+、Accelerate 1.13+，使用 FlashAttention 4 / CuTeDSL |
| CopyLoop | Python 3.11、CUDA 13、BF16、Triton Attention |
| LoopCache | Torch 2.9.1+、Transformers 4.55.0、Triton 3.5+ |

特别是 LoopSpec 和 LoopCache 对 Transformers 的版本要求不同。[GitHub](https://github.com/dualverse-ai/copyloop), [raw.githubusercontent.com](https://raw.githubusercontent.com/kaist-flexml-lab/loopspec/main/pyproject.toml), [raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/env/requirements.txt), [raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/pyproject.toml)

我的建议是：

- 每篇论文保留独立的原生复现环境。
- 统一平台只保留一个主环境。
- 将算法逻辑移植到统一 Runtime，而不是直接 import 四个仓库。
- 每次移植保留原始版本、配置和对应测试记录。

这样可以避免依赖冲突，也避免某篇论文的模型适配器偷偷改变其他算法的执行行为。

## 六、统一 Benchmark 应该怎样设计？

我建议建立三种独立的测试模式。它们不能混在一起，否则算法加速和 Serving 加速会互相干扰。

### 6.1 三种测试模式

<badge color="info">Mode A</badge>
**Single Request / Algorithm Correctness**

一次运行一个请求，验证算法本身。

- AR Token ID 对照。
- Draft Acceptance。
- Tree / Chain 状态变化。
- Rollback 正确性。
- 每种方法的 Loop 计算量。

---

<badge color="info">Mode B</badge>
**Static Batch / Execution Efficiency**

预先给定一批请求，不动态加入新请求。

- Batch Size：1 / 4 / 8 / 16 / 32。
- 不同请求长度。
- 不同接受率。
- GPU Row 利用率。
- CUDA Graph 和 KV 内存开销。

---

<badge color="success">Mode C</badge>
**Online Serving / System Performance**

真正模拟持续到达的请求。

- Poisson Arrival。
- Bursty Arrival。
- 动态 Request Admission。
- Continuous Batching。
- 不同并发度和输出长度。
- P50 / P95 / P99 延迟与 Goodput。

为什么必须分开？

例如 WaveFront 的公开代码已经有 Static Batch 和 Acceptance Emulation，但其 Batch Scheduler 明确不支持完成请求后的动态补入。LoopCache 也是固定输入 Batch，CopyLoop 的公开测量则是单请求顺序运行。它们都不能直接代表在线 Serving。[raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/src/decoding/scheduler_batch.py), [copyloop/docs/experiments.md at main · dualverse-ai/copyloop](https://github.com/dualverse-ai/copyloop/blob/main/docs/experiments.md), [raw.githubusercontent.com](https://raw.githubusercontent.com/zZzZ9zZ9/LoopCache/main/README.md)

### 6.2 统一实验指标

我建议从一开始就统一统计下面这些指标。

| 类别 | 指标 |
|---|---|
| 性能 | Committed Tokens/s、Requests/s、TPOT、TTFT |
| 延迟 | P50、P95、P99、E2E Latency |
| 投机效果 | Acceptance Rate、Accepted Tokens / Verify |
| 计算开销 | Recurrent Passes、Pre/Post Calls |
| 计算浪费 | Wasted Loop Passes、Rollback Work |
| 状态复用 | Reused Loop Passes、Resumed Nodes |
| Tree | Nodes Created、Expanded、Pruned、Max Width |
| KV | KV Read/Write Bytes、Cache Capacity、Memory Peak |
| 调度 | Queue Wait、Batch Size、Row Occupancy、Admission Delay |

其中我认为有两个指标尤其重要：

\[
\text{Useful Work Ratio}
=
\frac{\text{最终可复用的 Loop 计算}}
{\text{总 Loop 计算}}
\]

以及：

\[
\text{Committed Throughput}
=
\frac{\text{实际提交的正确 Token 数}}
{\text{GPU 时间}}
\]

这两个指标能够直接支持我们后续研究的 Rollback-Aware Scheduling。

不要把 Draft Token 数当成实际生成 Token 数，也不要只看 Acceptance Rate。

### 6.3 统一正确性协议

这部分必须提前做好，否则后面会出现很难解释的实验结果。

我建议：

1. 第一阶段所有算法使用 Greedy Decoding。
2. 固定模型权重、Tokenizer、Prompt Format、Dtype 和 Attention Backend。
3. 所有无损算法首先与同一个 AR Reference 对照。
4. 记录第一次 Token 分歧的位置及其 Logit 差异。
5. Sampling 阶段使用位置索引的随机数，而不是依赖执行顺序的全局 RNG。
6. LoopSkim 的 Fixed Gumbel、WaveFront 的 Speculative Sampling 等仍然按照各自正确的采样机制实现。

尤其要注意 BF16 的 Batch Shape 数值漂移。WaveFront 已经记录了这一问题，因此我们应该同时报告 Token Match Rate 和 Logit Difference，而不能把所有不一致都直接归因于算法错误。[raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/experiments/exp2_spec_bench/run.py), [raw.githubusercontent.com](https://raw.githubusercontent.com/summerbro-hhj/wavefront-decoding/main/src/decoding/benchmark.py)

### 6.4 第一轮 Workload

不要一开始就引入太多数据集。

| 数据集 | 用途 |
|---|---|
| Spec-Bench | 投机解码接受率、Token 吞吐 |
| GSM8K | 推理任务、较长生成 |
| MATH-500 | 复杂推理和长输出 |
| HumanEval+ / MBPP+ | 代码生成、上下文重复 |
| LongBench / GovReport | 长上下文 KV 和 Memory 优化 |

其中 Spec-Bench、GSM8K、MATH-500 是第一阶段最合适的组合。CopyLoop 和 LoopSpec 已经有相应的任务准备和评分实现，可以参考其 Prompt Protocol。[copyloop/docs/experiments.md at main · dualverse-ai/copyloop](https://github.com/dualverse-ai/copyloop/blob/main/docs/experiments.md), [GitHub - kaist-flexml-lab/loopspec: Pipelined Self-Speculative Decoding for Looped Transformer](https://github.com/kaist-flexml-lab/loopspec)

之后增加专门的 Serving Workload：

- 短 Prompt + 短 Decode。
- 长 Prompt + 短 Decode。
- 短 Prompt + 长 Decode。
- 长 Prompt + 长 Decode。
- 突发到达的请求。
- 不同长度请求混合。

---

## 七、实际开发顺序：不要一次性实现所有论文

我建议分成五个里程碑。

1. **P0：Model Runtime + AR Reference**

<badge color="success">第一优先级</badge>

- 基于 LoopSpec 的模型适配和 SGLang ModelRunner。
- 统一 `LoopModelAdapter`。
- 实现 Prefill、单次 Recurrent Step、Readout。
- 实现统一 KV / State 接口。
- 完成 Ouro-1.4B AR。

验收：同一模型、同一执行后端下，AR 输出和计算过程稳定可复现。

2. **P1：基础 Speculative Runtime**

- WaveFront。
- LoopSpec。
- CopyLoop。
- 统一 Work Queue。
- Chain / Bounded Fork。
- Full-depth Commit 和 Rollback。

验收：三种算法使用同一模型执行接口，能够运行相同测试集，并输出统一的计算统计。

3. **P2：Batch 与 Online Scheduler**

- Static Batch。
- Multi-Request State Pool。
- Continuous Admission。
- Global Runnable Work Queue。
- 不同请求的跨深度合批。

验收：AR 和 WaveFront 能够在真实请求到达场景下运行，并且不会因为某个请求结束而导致整个 Batch 停顿。

4. **P3：Tree Runtime**

- LoopFill。
- LoopSkim。
- LoopAhead（需要 LAD）。
- Tree Scoring。
- Top-N Pruning。
- Multi-depth Verification。
- Root Promotion / Suspend / Resume。

验收：不同树结构能够使用同一套节点管理、状态保存和回滚机制。

5. **P4：高级执行与内存优化**

- LoopCache。
- DAS-Wave。
- PackLoop。
- Huginn-3.5B / Raven 32-depth。
- Triton / CUDA Graph 优化。

验收：所有算法可以在相同 Serving Runtime 下比较吞吐、延迟、计算浪费和显存开销。

---

## 八、我建议最终的代码仓库结构

下面这个结构已经足够开始实现，不需要先构建过于复杂的插件系统。

```text
loop-inference/
│
├── configs/
│   ├── models/
│   │   ├── ouro14.yaml
│   │   └── huginn35.yaml
│   ├── algorithms/
│   │   ├── ar.yaml
│   │   ├── wavefront.yaml
│   │   ├── loopspec.yaml
│   │   ├── copyloop.yaml
│   │   ├── loopfill.yaml
│   │   ├── loopskim.yaml
│   │   └── packloop.yaml
│   └── workloads/
│
├── model/
│   ├── interface.py
│   ├── ouro.py
│   ├── raven.py
│   └── huginn.py
│
├── runtime/
│   ├── loop_executor.py
│   ├── batch_builder.py
│   ├── state_bank.py
│   ├── kv_manager.py
│   ├── cuda_graph.py
│   └── attention.py
│
├── speculation/
│   ├── node.py
│   ├── tree.py
│   ├── chain.py
│   ├── verifier.py
│   ├── sampling.py
│   └── policies/
│       ├── ar.py
│       ├── wavefront.py
│       ├── loopspec.py
│       ├── copyloop.py
│       ├── loopahead.py
│       ├── loopfill.py
│       ├── loopskim.py
│       ├── das_wave.py
│       ├── loopcache.py
│       └── packloop.py
│
├── scheduler/
│   ├── offline_scheduler.py
│   ├── static_batch_scheduler.py
│   ├── online_scheduler.py
│   ├── admission.py
│   └── global_work_queue.py
│
├── serving/
│   ├── sglang_adapter.py
│   ├── request_manager.py
│   └── streaming.py
│
├── benchmark/
│   ├── correctness.py
│   ├── throughput.py
│   ├── latency.py
│   ├── workload.py
│   └── profiler.py
│
└── tests/
    ├── test_ar_equivalence.py
    ├── test_wavefront.py
    ├── test_rollback.py
    ├── test_kv_reuse.py
    └── test_tree.py
```

## 九、最终建议：到底应该 Fork 哪个项目？

我的选择比较明确：

<badge color="success">推荐方案</badge>
**以 LoopSpec 的 SGLang Recurrent Model Integration 为起点，但重写 Speculative Scheduler。**

- 从 LoopSpec 借用模型加载、模型执行和 GPU State 管理。
- 从 WaveFront 借用模型无关的 Recurrent Execution API。
- 从 CopyLoop 借用 Suffix Lookup 和 Chain 管理。
- 从 LoopCache 借用 KV Layout、Dynamic/Cyclic Execution 的实现。
- 自己实现多请求 Global Scheduler。

不建议：

- 直接以 LoopCache 为基础：它缺少在线 Serving 框架。
- 直接以 WaveFront 为基础：它的实验框架不是 Continuous Batching Server。
- 直接以 CopyLoop 为基础：它目前仍然是单请求研究 Decoder，且 Backend 尚未统一。
- 直接以 LoopSpec 的 `--loopspec` 模式为基础：它的 Speculative Scheduler 有明确的单请求限制。

**一个关键判断：目前这四个公开项目都没有直接提供我们最终需要的高并发、多请求、动态投机状态管理框架。** 这是需要自己建设的部分，而不是简单整合几个现成的 Server。

我建议我们现在先把 P0 和 P1 做好，不要立即实现 Global Speculation Forest。首先让 AR、WaveFront、LoopSpec、CopyLoop 在相同的 Model Executor 下运行，保证模型输出、KV、Loop Progress 和计时口径统一。

然后再把 P2 的 Online Scheduler 建起来。这样后面研究 Rollback-Aware Scheduling、Global Tree Pruning、PackLoop 时，就不会因为底层架构不一致而反复重构。

下一步我可以把这个方案进一步落实为一份可直接交给编码 Agent 的工程设计文档，包含模块接口、类定义、调用流程和 P0/P1 的逐文件开发任务。

<MemoryCite />

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>总结一下我们之前对采样Forest的角度在动态负载做优化的思路，总结成一个md文档</strong></p></td></tr></tbody></table>

已将我们之前关于 **Global Speculation Forest 在动态负载下的联合优化思路**整理成一份 Markdown 研究设计文档。

**[下载 Loop_Global_Speculation_Forest.md](files/001-下载 Loop_Global_Speculation_Forest.md)**

文档包含以下核心内容：

| 模块 | 主要内容 |
|---|---|
| 研究动机 | Loop 投机验证的计算成本、错误传播与回滚浪费 |
| Forest 抽象 | 每请求独立投机树，全局统一管理和调度 |
| 动态预算 | 根据负载、候选质量、计算进度分配不同请求的投机预算 |
| 分支优化 | Primary / Shadow / Dormant、渐进式 Loop 计算投资 |
| 回滚风险 | 高置信度长后缀与低置信度短后缀之间的权衡 |
| KV 优化 | Request × Loop Row、边际执行成本、Row Bundle Selection |
| 调度算法 | 统一优化目标、约束及调度伪代码 |
| Novelty 分析 | 与 LoopFill、LoopAhead、PackLoop 等九项工作的区别 |
| 实验规划 | 强 Baseline、消融实验、动态负载测试、Go/No-Go 标准 |

文档特别明确了三个原则：

- **Forest 是全局资源优化的抽象，而不是简单地合并多棵投机树。**
- **提前检查只是辅助优化手段，不作为研究主线。**
- **联合优化树拓扑、Loop 计算进度与 GPU 物理执行成本，最终追求高负载下的有效 Token 吞吐。**

同时修正了此前回滚收益模型中的一个问题：已执行的错误路径计算属于沉没成本，后续调度应该依据未来增量收益，而不是试图挽回已经发生的计算浪费。

文档中的算法、公式和实验验收标准均标注为待验证的研究设计，尚未声称获得实际加速结果。<MemoryCite />

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>看看这个思路是什么意思，具体怎么样</strong></p>&#10;<p style="margin:0 0 8px"><strong><em>Attachment: <a href="files/002-loop_rejection_report.html">loop_rejection_report.html</a></em></strong></p></td></tr></tbody></table>

我看了这份《Loop Transformer 投机解码被拒绝 Token 规律对比报告》。它与我们之前讨论的 Global Speculation Forest 有很强的联系，而且比直接设计一个复杂的 Forest Scheduler 更进一步：**它正在研究投机树节点的生存概率是否可以被低成本地预测，以及我们能否利用 Loop 的逐层收敛特性，避免在错误路径上投入过多计算。**

我的初步评价是：**这是一份有价值的机制探索实验，但目前还不是一个完整的加速算法。** 它最有价值的地方不是发现 Top-5 能覆盖大部分错误，而是发现候选预测的不确定性、跨 Loop 的预测变化、最终候选排名之间存在一定规律。这些规律可能帮助我们决定什么时候分叉、什么时候继续向后 Draft、什么时候应该等待更深的 Loop。

## 一、这份报告实际上在做什么？

它没有直接运行 WaveFront 或 LoopFill 的投机流水线，而是先做了一个更加基础的诊断实验。

对于同一个 Prefix，分别观察模型在不同 Loop 深度下的输出分布：

Ouro-1.4B：4 次 Loop

{#each [1,2,3,4] as d}

**R{d}**

*{d===4?"Target":"Draft"}*

{#if d<4}<icon name="arrow-right" color="secondary" size="xs"/>{/if}
{/each}

---

Huginn-0125：32 次 Loop

{#each [1,2,4,8,16,24,32] as d}

R{d}

*{d===32?"目标":"观察"}*

{/each}

*对齐相同的输入前缀，观察中间深度的预测与最终深度的预测有何区别。*

定义第 \(r\) 个 Loop 的输出分布为 \(p_r\)，完整深度的输出分布为 \(p_R\)。

贪心预测发生拒绝的条件是：

\[
\arg\max_x p_r(x)\ne \arg\max_x p_R(x)
\]

报告主要研究三件事情：

- 在最终预测发生变化之前，能不能知道当前 Draft 不可靠？
- 当前 Top-1 错误时，最终正确 Token 是否通常位于当前 Top-2、Top-5？
- 不同 Loop 之间的 Hidden State 或预测分布变化，能不能帮助我们判断候选是否应该继续计算？

这些问题正好对应我们之前 Forest 设计中的风险估计、分支扩张和计算资源分配。<FileCite ref="turn0file0" line_range_start={267} line_range_end={297}/>

## 二、这份报告发现了什么？哪些发现真正有价值？

### 1. 投机失败具有比较强的可预测性

报告发现，最有效的跨模型信号是 Top-1 与 Top-2 的概率差：

\[
m_r=p_r(x_1)-p_r(x_2)
\]

这个 Margin 越小，当前预测被最终模型拒绝的风险通常越高。

<card gap={2}>
  **Margin 预测拒绝的 AUROC**

AUROC 越接近 1，区分正确和错误 Draft 的能力越强；0.5 相当于随机排序。

  <grid columns={2} gap={4}>
    <grid-item>
      **Ouro-1.4B**
      {#each [{r:"R1",a:0.888},{r:"R2",a:0.898},{r:"R3",a:0.908}] as x}

{x.r}
 |
{x.a.toFixed(3)}

      {/each}
    </grid-item>
    <grid-item>
      **Huginn-0125**
      {#each [{r:"R4",a:0.812},{r:"R8",a:0.857},{r:"R16",a:0.882},{r:"R24",a:0.898}] as x}

{x.r}
 |
{x.a.toFixed(3)}

      {/each}
    </grid-item>
  </grid>
</card>

而且报告尝试了将 Hidden State、跨轮变化、原生 Gate 等特征组合起来，发现相较于简单的输出分布特征，额外收益通常很小。<FileCite ref="turn0file0" line_range_start={300} line_range_end={316}/>

这意味着我们暂时没有必要设计复杂的拒绝预测网络。对于 Forest 调度器，Margin 可以作为第一个廉价的排序信号。

但 AUROC 高不代表 Margin 本身就是准确的接受概率。后续需要按模型、Loop 深度进行概率校准。

### 2. 大部分中浅层错误，并不需要很宽的投机树

这是报告中对我们最有价值的一组数据。

我根据报告中的拒绝次数和候选排名，重新计算了**所有位置上的候选覆盖率**，而不是只看被拒绝的 Token。

<card gap={3}>
  **真实目标 Token 被候选集合覆盖的概率**

<row align="center" gap={1}>

*Top-1*

*Top-2*

*Top-5*

</row>
  {#each [{m:"Ouro R2",v:[82.64,92.36,96.53]},{m:"Ouro R3",v:[95.49,98.78,99.83]},{m:"Huginn R8",v:[87.33,95.31,98.78]},{m:"Huginn R16",v:[96.18,98.78,99.83]}] as x}

**{x.m}**
{#each x.v as v,i}

{v.toFixed(2)}%

{/each}

  {/each}

*根据独立确认集的 576 个 TF 位置计算。表示单位置贪心目标覆盖率，不是端到端接受率或加速比。*

</card>

具体来说：

| 模型 | Top-2 相比 Top-1 的增益 | Top-5 相比 Top-2 的增益 |
|---|---:|---:|
| Ouro R2 | +9.72 pp | +4.17 pp |
| Ouro R3 | +3.29 pp | +1.05 pp |
| Huginn R8 | +7.98 pp | +3.47 pp |
| Huginn R16 | +2.60 pp | +1.05 pp |

这说明，**第二个候选的边际价值远远大于第三、第四、第五个候选的平均价值。**

对于高负载 Serving，我认为这比固定构建一个 Top-5 或 Top-8 的树更有启发性。我们可能只需要在少部分高风险位置增加一个备用分支，而不是全面扩张 Tree。

### 3. 不是所有低置信度位置都值得增加分支

报告中 Ouro 的熵分布实验揭示了一个容易被忽略的现象。

当预测错误发生在不同熵区间时，正确 Token 在候选分布中的排名差别非常大。

<card gap={2}>
  **Ouro：被拒绝 Token 的 Top-5 覆盖率**

*按照当前 Draft 的预测熵进行划分*

  <Chart content={{"chartType":"bar","xKey":"entropy","series":[{"dataKey":"r1","label":"R1","valueSuffix":"%"},{"dataKey":"r2","label":"R2","valueSuffix":"%"}],"yAxisMin":0,"yAxisMax":100,"data":[{"entropy":"0–3","r1":100,"r2":100},{"entropy":"3–6","r1":93.8,"r2":94.1},{"entropy":"6–9","r1":73.7,"r2":72.4},{"entropy":"≥9","r1":43.4,"r2":44.4}]}}/>

*数据来自报告内嵌的 entropy_regime_breakdown。*

</card>

这个结果非常值得关注。

直觉上，我们容易认为：

> 模型越不确定，就越应该增加候选数量。

但是报告实际上提示了另一种可能：

- **低熵：** Top-1 通常足够。
- **中等熵：** 少数候选之间发生竞争，增加 Top-2 分支可能最划算。
- **极高熵：** 整个分布尚未有效收敛，盲目增加 Top-K 也很难覆盖正确 Token，应该考虑等待更深的 Loop。

也就是说，**分支宽度不一定应该随着不确定性单调增长。**

这比简单的 Confidence-based Tree Expansion 更值得研究。

### 4. Loop 的预测收敛不是单调的

报告中 Huginn 有 14.1% 的位置出现了跨深度先对后错的现象。

例如，一个位置可能具有如下轨迹：

*假设最终目标预测为 A*

{#each [{r:1,t:"B"},{r:2,t:"A"},{r:4,t:"C"},{r:8,t:"A"},{r:16,t:"A"},{r:24,t:"A"},{r:32,t:"A"}] as x}

*R{x.r}*

Relative throughput: 100%

{x.t}

{/each}

*示意：R2 已经预测正确，但 R4 又出现了错误预测，随后才恢复。*

因此，如果我们采用非常激进的中间剪枝策略，每当更深的 Loop 与原来的预测不一致，就立即删除旧分支，反而可能删除最后真正正确的路径。

这为我们之前讨论的 Suspend / Resume 提供了实验动机：**中间反馈应该改变分支的计算优先级，而不一定立即决定分支的生死。** <FileCite ref="turn0file0" line_range_start={510} line_range_end={513}/>

---

## 三、结合我们的研究，我认为这份报告指向一个新的权衡关系

之前我们研究的主要是：

> 给一棵投机树多少节点预算？

现在可以进一步研究：

> 当某个位置的预测不可靠时，应该继续扩张候选树，还是让这个位置先经过更多 Loop，获得更加准确的预测？

这是两个完全不同的优化方向。

我将其称为 **Depth–Breadth Tradeoff（循环深度与候选宽度的权衡）**。

**方案 A：扩大候选宽度**

[Diagram available in the HTML export.]

在较浅的 Loop 就启动多个分支，以增加正确路径覆盖率，但后续可能产生大量无效计算。

---

**方案 B：增加预测深度**

[Diagram available in the HTML export.]

暂时不启动不可靠的后缀，等父节点获得更成熟的预测再开始投机。

报告的数据恰好支持这个比较。

| 执行选择 | 单位置目标覆盖率 |
|---|---:|
| Huginn R8，Top-1 | 87.33% |
| Huginn R8，Top-2 | 95.31% |
| Huginn R16，Top-1 | 96.18% |
| Huginn R8，Top-5 | 98.78% |
| Huginn R16，Top-2 | 98.78% |

**Huginn R8 的两个候选，与 R16 的一个候选，具有非常接近的单位置覆盖率。**

但二者的执行成本完全不同：

- R8 Top-2：可以提前启动两个分支，但消耗更多投机计算资源。
- R16 Top-1：启动时间更晚，但只需要维护一个分支。

更关键的是，父节点的 R9–R16 本来就是 Full-depth Verification 必须完成的计算。等待它继续收敛，并不意味着额外增加八次父节点计算，而是牺牲了八个 Loop Step 的子节点提前执行机会，同时可能增加一次 Readout 的成本。

这就是 Loop Transformer 特有的优化机会。

## 四、怎么和我们的 Global Speculation Forest 结合？

我认为可以把 Forest 中的每个节点从「只负责预测下一 Token」变成一个具有多种扩展选择的节点。

{@body const [load,setLoad]=DIL.useState("high")}
<card gap={3}>
  **动态负载下的投机预算分配**
  <segmented-control options={[{"label":"低负载","value":"low"},{"label":"中负载","value":"mid"},{"label":"高负载","value":"high"}]} value={load} onChange={setLoad}/>

*以下是拟议策略的示意，而不是已经测得的最优配置。*

  {#each [{name:"Request A",conf:"高置信度",desc:load==="high"?"保留短单链": "延伸主路径",a:load==="low"?6:load==="mid"?4:2,b:0},{name:"Request B",conf:"Top-1 / Top-2 竞争",desc:load==="high"?"仅有高收益时保留备用": "选择性双分支",a:load==="low"?4:load==="mid"?3:2,b:load==="low"?3:load==="mid"?2:1},{name:"Request C",conf:"极高熵，尚未收敛",desc:"父节点继续推进，等待更深 Readout",a:0,b:0}] as r}

**{r.name}** | *{r.conf}*

{#if r.a>0}

Root

{#each Array.from({length:r.a}) as _,i}
<icon name="arrow-right" size="xs" color="secondary"/>

A{i+1}

{/each}

{#if r.b>0}

备选

{#each Array.from({length:r.b}) as _,i}
<icon name="arrow-right" size="xs" color="secondary"/>

B{i+1}

{/each}

{/if}
{:else}

R8

<icon name="arrow-right" color="secondary"/>

R16

*暂缓投机*

{/if}

*{r.desc}*

  {/each}
</card>

这样，整个 Forest 就有三个优化维度：

| 优化维度 | 调度操作 |
|---|---|
| Breadth | 是否增加备用分支 |
| Horizon | 每条路径允许提前生成多少 Token |
| Recurrent Depth | 在哪个 Loop 深度进行 Readout、创建或重新评估分支 |

对于当前节点，定义三个可选操作：

\[
a\in\{\text{Extend},\text{Fork},\text{Wait}\}
\]

- Extend：继续扩展当前主路径。
- Fork：创建或推进备用路径。
- Wait：暂缓后缀扩张，等待祖先节点更成熟的 Readout。

我认为真正值得优化的是：

\[
\boxed{
\max_{\mathcal A}
\frac{\mathbb E[\text{有效计算推进量}]}
{T_{\mathrm{GPU}}(\mathcal A)}
}
\]

其中 \(\mathcal A\) 是从整个 Forest 中选择的一组执行操作。

这里特别需要考虑 Loop 的一个属性：**一次祖先节点的中间 Readout，可能同时改变其所有后代节点的计算价值。**

这意味着在高负载下，与其继续计算某棵树的十个不可靠后代，不如让祖先正常推进，并将原本给后代的 GPU 预算分配给其他请求。

---

## 五、这份报告目前存在什么问题？

我认为有五个问题需要认真处理。

### 1. 研究的还不是真实投机树上的错误

报告使用 Teacher Forcing，在同一个给定前缀下比较不同 Loop 的预测。

但真实的 Speculative Tree 存在大量未验证的祖先节点。例如：

```text
已验证前缀 P
      |
   A（未验证）
      |
   B（未验证）
      |
   C（待扩展）
```

即使 C 的预测 Margin 很大，只要 A 是错误的，C 的整个计算状态都会失效。

所以我们真正需要估计的是：

\[
P(v\text{ 存活})
=
\prod_{u\in path(v)}
P(u\text{ 被接受}\mid
\text{祖先被接受},\mathcal F)
\]

不能直接用单节点的 Margin 代表整条路径的可靠程度。

### 2. 样本规模仍然偏小

报告的确认集只有 9 个独立来源、576 个 TF 位置。Huginn 的真实 AR 验证只有 24 个位置。<FileCite ref="turn0file0" line_range_start={549} line_range_end={560}/>

特别是 Huginn R24，确认集一共只有 8 次拒绝。在这种规模下，Top-5 覆盖率和 AUROC 都存在较大的统计不确定性。

报告中的低熵零拒绝也不能直接作为安全早退保证。例如 Ouro R2 的低熵样本是 145 个，观测到零拒绝，并不意味着真实拒绝概率必然为零。

另外，报告概览中的 Huginn R1/R2 的 0.8%/1.4% 实际是高置信错误在被拒样本中的占比，不是低熵样本的条件拒绝率。两种统计口径需要区分。

### 3. Greedy 与随机 Sampling 必须分开

报告也意识到了这一点。

对于标准单候选随机投机采样，平均拒绝概率为：

\[
P_{\mathrm{reject}}
=
\frac12\sum_x|p_R(x)-p_r(x)|
\]

拒绝后的修正分布为：

\[
p_{\mathrm{res}}(x)
=
\frac{[p_R(x)-p_r(x)]_+}
{\sum_y[p_R(y)-p_r(y)]_+}
\]

<grid columns={2} gap={3}>
  <grid-item>

*Huginn R8：贪心被拒目标 Top-5 覆盖*

    **90.4%**

Relative throughput: 90.4%

  </grid-item>
  <grid-item>

*Huginn R8：T=1 随机采样残差 Top-5 覆盖*

    **64.5%**

Relative throughput: 64.5%

  </grid-item>
</grid>

因此，窄分支策略在 Greedy 下表现很好，不代表在高温 Sampling 下也有同等收益。

当然，只维护 Top-K 投机分支并不必然有损，只要完整目标采样和候选未命中时的回退机制仍然正确。

### 4. 获取预测信号本身需要付出成本

Ouro 的原生 Gate 和部分 Hidden State 特征能够在不运行 LM Head 时获得约 0.83 的 AUROC。

Huginn 不同。其纯 Hidden State 特征的区分能力大多接近随机，可靠信号需要经过 Coda 和词表投影才能获得。

这意味着不能为了进行动态剪枝，每个 Loop 都无条件计算一次 LM Head。

对于 Huginn，可能需要在少数预设深度做检查，例如 R4、R8、R16，然后进一步优化哪些节点值得执行 Readout。

### 5. 单纯的置信度驱动扩树，Novelty 不够

我重新核对了相关工作。

- EAGLE-2 已经使用上下文相关的候选置信度设计动态投机树。[EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://aclanthology.org/2024.emnlp-main.422/)
- LoopSpec 已经使用更深层的 Residual Proposal 和置信度变化选择性创建第二分支。[LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2609.17184)
- LoopAhead 已经利用中间 Loop 反馈暂停和恢复不同分支。[LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.org/abs/2610.21594)
- LoopFill 已经通过浅层候选评分与 Top-N 选择组织多来源投机树。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2611.19649)

所以，如果最终方案只是 Margin 小就增加 Top-K，Margin 大就保留 Top-1，我认为不足以支撑一篇有竞争力的论文。

更值得探索的是：**预测深度与投机宽度是否具有可替代性，以及这种可替代关系如何随 Serving 负载变化。**

---

## 六、我建议接下来做什么实验？

不要急着把所有特征接入 Scheduler。根据奥卡姆剃刀原则，我认为只需要先验证三件事。

| 实验 | 具体内容 | 研究目的 |
|---|---|---|
| P0：Depth–Breadth 曲线 | Ouro 深度 1/2/3，Huginn 深度 4/8/16/24；Top-K=1/2/3/5，按 Margin 和熵分桶 | 找到不同深度、不同分支宽度之间的替代关系 |
| P1：真实投机轨迹 | 基于 WaveFront 和 LoopFill，记录每个节点的 Margin、祖先状态、后代数量、最终存活情况、废弃 Loop 数 | 验证单位置规律是否适用于真实 Tree |
| P2：动态负载下的策略对比 | 固定单链、固定 Top-2、Margin-gated Top-2、动态 Depth–Breadth，最后加入跨请求资源分配 | 判断复杂策略能否真正提高高负载吞吐 |

其中 P0 我认为最重要的不是继续画 AUROC，而是画出下面这种曲线：

**目标实验图：投机投入与有效收益的 Pareto Frontier**

[Diagram available in the HTML export.]

*这是预期需要构建的实验图，不是报告中已有的测量结果。不同点对应不同 Draft Depth、Top-K 与投机路径长度。*

最终需要找到的是不同负载下的最优执行区域，而不仅是拒绝率最低的配置。

如果所有动态策略都不能显著超过充分调优的固定 Top-1/Top-2，那么就说明这条方向没有足够的系统收益，不应该继续增加复杂度。

## 七、总体评价

| 评价维度 | 我的判断 |
|---|---|
| 机制探索价值 | 高 |
| 实验方向合理性 | 高 |
| 当前算法创新性 | 尚未形成 |
| 跨模型泛化证据 | 初步成立 |
| 高负载加速证据 | 暂无 |
| 继续投入价值 | 值得做下一轮机会验证 |

**我认为这份报告真正带来的启发，是让我们从「如何剪一棵已经生成的树」转向「什么时候值得生成和计算这棵树」。**

对于普通 AR Speculative Decoding，Draft Model 的预测深度通常相对固定；而 Loop Transformer 可以在多个中间深度获取越来越成熟、但并非严格单调的预测。

因此，我们有机会把原来的 Tree Budget Allocation 扩展为：

**在动态负载下，联合选择 Draft 的产生深度、分支宽度和后缀长度，并利用祖先节点的自然收敛，减少不必要的投机计算。**

我认为这个方向比之前单纯的 Global Top-N Forest Pruning 更有 Loop Transformer 的特化价值。不过，目前报告只能支持机制假设，不能证明实际加速。我建议优先验证 Depth–Breadth 的成本收益曲线，再决定是否将它作为论文主线。

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>总结一个md文档</strong></p></td></tr></tbody></table>

已整理成一份完整的 Markdown 研究设计文档，可直接交给研究 Agent，作为下一阶段实验的指导材料。

**[下载 Loop_Depth_Breadth_Forest_Research.md](files/003-下载 Loop_Depth_Breadth_Forest_Research.md)**

文档主要包含：

| 章节 | 内容 |
|---|---|
| 研究动机 | 从已有 Forest 联合剪枝转向动态投机计算投资 |
| 实验发现 | Ouro、Huginn 的拒绝规律、Margin、Entropy、Top-K 覆盖率及跨深度预测变化 |
| 核心假设 | Depth–Breadth Tradeoff：更早的宽树与更晚的窄树之间的权衡 |
| 算法设计 | Extend、Fork、Wait 三种操作，以及祖先风险与路径生存概率 |
| Serving 调度 | 动态负载、跨请求资源分配、GPU 边际执行成本 |
| 正确性 | Greedy、随机采样、KV 状态一致性 |
| 实验规划 | P0–P2 实验顺序、八组策略消融、统计指标及 Go/No-Go 标准 |
| Novelty 分析 | 与 LoopSpec、LoopFill、LoopAhead、LoopSkim、PackLoop 等工作的区别 |

**文档的核心研究问题是：**

> 利用 Loop Transformer 自身预测逐步收敛的特性，在动态负载下联合决定 Draft 的产生深度、分支宽度、前瞻长度和计算投入，以更少的无效投机计算获得更高的 Serving 吞吐。

我重新核对了 HTML 内嵌统计数据，并明确区分了已有实验证据与待验证假设。目前仍未有真实投机流水线和高负载 Serving 的加速证据，因此文档优先安排机会验证实验，而不是直接建设复杂的调度系统。

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>怎么看目前的思路和进度</strong></p>&#10;<p style="margin:0 0 8px"><strong><em>Attachment: <a href="files/004-agent_review_report_20261205.md">agent_review_report_20261205.md</a></em></strong></p></td></tr></tbody></table>

# Global Speculation Forest：当前研究思路与实验进度评估

我仔细看完了 12 月 5 日的 Agent Review Report。我的判断是：

**我们已经从概念设计进入了有实际性能结果的系统原型阶段，而且 Huginn 上出现了相当值得重视的正面结果。但是，目前还没有证明最初提出的 Global Speculation Forest 算法本身具有普遍的加速优势。**

更准确地说：

- Huginn：已经找到一个能够在多个 Batch Size 下超过现有投机基线的候选方案。
- Ouro-1.4B：多轮算法调整都没有超过强基线，形成了比较明确的负结果。
- Ouro-2.6B：目前 B16 仍然落后，B64 尚无有效测速结果。
- Depth–Breadth：已经完成若干机制对照，但还没有找到有效的动态深度与宽度策略。
- Global Forest：基本架构和全局预算分配已经实现，但真正的跨请求异质资源分配收益尚未得到证明。

我认为现在最需要做的不是继续增加算法复杂度，而是**重新明确哪些机制已经产生了收益、收益来自哪里，以及下一步应该集中在哪个问题上。**

---

## 一、目前实际取得了什么进展？

### 1. 系统架构已经越过了最初的原型阶段

目前的实现不是简单地在 WaveFront 或 LoopFill 外面包一个调度器。

已经建立了：

- 基于 SGLang ModelRunner 的共享执行底座。
- ForestController，负责管理候选节点和请求间预算。
- Recurrent State 和 KV 管理。
- 祖先依赖、循环深度和 KV 可见性约束。
- 暂停、恢复、淘汰和计算状态复用。
- 统一的 AR 和九个投机基线对照。
- 固定实验计划、运行配置、输出见证和结果审计。

当前 Forest 的核心机制是：

1. 每个 Request 保留自己的逻辑投机树。
2. 每个请求的精确 Root 得到优先推进。
3. 在同一个活跃 Batch 内，对不同请求的候选节点进行全局评分和预算分配。
4. 满足祖先依赖和 KV 可见性的节点才允许执行。
5. 被暂停的节点可以保留已有计算进度。

这已经是一个有实际执行能力的 Global Forest 原型，而不是单纯的算法模拟。<FileCite ref="turn2file0" line_range_start={31} line_range_end={50}/>

不过要注意：这里的 Global 主要是同一个执行 Batch 内的跨请求联合分配，不是跨独立 Batch 共享未来计算结果。

### 2. 当前最好的配置已经明确

目前 Huginn 上表现最好的配置为：

`load_single16_middle12_copy8_quiet_metadata`

具体行为：

| 活跃请求数 A | 候选预算 N | Suffix 预算 Q | 策略 |
|---|---:|---:|---|
| A ≤ 4 | 16 | 4 | 单分支为主 |
| 5 ≤ A ≤ 8 | 12 | 4 | 缩小候选预算 |
| A > 8 | 3 | 0 | 关闭 Suffix 查询 |

并且目前使用固定的 R8/R16/R24 读出深度。

这是一个根据活跃请求数动态切换资源预算的策略，而不是根据每个 Request 的置信度进行完整的动态深度和宽度优化。<FileCite ref="turn2file0" line_range_start={46} line_range_end={60}/>

这一区别很重要。

我们已经证明了：

**根据系统负载改变 Forest 的资源预算，是有机会产生实际收益的。**

但尚未证明：

**根据每个 Request 的预测质量和剩余计算价值进行联合资源分配，比简单的活跃请求数分档更好。**

后者才是我们最初想研究的核心。

---

## 二、最重要的实验结果：Huginn 已经出现正面突破

这是当前最值得重视的成果。

四个完整面板分别是：

- d8 historical
- d8 independent
- d4 historical
- d4 independent

每个面板包含 B=1/2/4/8/16/32/64 七档。

<badge color="success">28 / 28 个配置领先同轮九个投机基线</badge>

这里的 28 是四个面板 × 七个 Batch Size，不代表 28 次独立重复试验。

### 1. 实际吞吐结果

<Chart content={{"chartType":"line","meta":{"title":"Huginn d4 historical：Forest 吞吐","description":"单位：output tokens/s。仅展示一个代表性面板。"},"xKey":"batch","series":[{"dataKey":"forest","label":"Global Forest"},{"dataKey":"ar","label":"AR Reference"}],"data":[{"batch":"1","forest":19.907,"ar":11.8},{"batch":"2","forest":40.372,"ar":22.5},{"batch":"4","forest":80.085,"ar":44.5},{"batch":"8","forest":148.062,"ar":85.8},{"batch":"16","forest":204.943,"ar":70.2},{"batch":"32","forest":375.241,"ar":141.8},{"batch":"64","forest":492.027,"ar":284.5}]}}/>

AR 数值为根据报告相对加速比反算的近似值，仅用于理解趋势；Forest 数据为报告实测值。

相对于同轮最强九个投机基线：

| Batch | d4 historical | d4 independent |
|---:|---:|---:|
| 1 | +21.39% | +20.49% |
| 2 | +21.98% | +23.42% |
| 4 | +26.44% | +23.79% |
| 8 | +44.61% | +25.66% |
| 16 | +31.01% | +36.81% |
| 32 | +65.64% | +66.51% |
| 64 | +77.26% | +64.98% |

d8 面板的领先幅度则明显小得多，尤其 historical 的 B16 只有 +0.45%，B64 只有 +2.12%。<FileCite ref="turn2file0" line_range_start={71} line_range_end={104}/>

### 2. 这个结果说明了什么？

我认为至少有三个积极信号。

**第一，Forest 并非只能在小 Batch 下发挥作用。**

在 Huginn 上，B16、B32、B64 都有领先结果。这对我们原来希望解决的高负载 Serving 问题非常重要。

**第二，动态预算策略具有实际潜力。**

随着活跃请求数增加，候选预算从 16 收缩到 12，再收缩到 3，同时关闭 Suffix 查询。这说明投机计算不应该使用固定预算。

**第三，独立请求面板也出现了领先。**

这比所有请求完全相同的 historical 面板更有参考价值，因为它至少开始涉及请求之间的差异。

### 3. 但是，这个正面结果还不能直接归因于 Forest 算法

这是我最想提醒的地方。

当前最好配置同时包含：

- Forest 的跨请求候选预算分配。
- Shared-Coda Cache。
- Quiet Metadata 执行。
- Suffix 查询开关。
- 按活跃请求数切换 N/Q。

所以目前真正证明的是：

**这一整套执行与调度组合在 Huginn 上有效。**

并没有证明其中最核心的全局置信度分配单独有效。

而且，d4/d8 是对手配置的 Draft 标签，Forest 自身四个面板均使用 R8/R16/R24。不能把 d4 面板的领先解释成 Forest 自己采用了更浅的 Draft Depth。<FileCite ref="turn2file0" line_range_start={52} line_range_end={60}/> <FileCite ref="turn2file0" line_range_start={128} line_range_end={145}/>

因此，我会把 Huginn 的结果评价为：

<badge color="success">Strong Positive System Result</badge>

但还不是：

<badge color="warning">Proven Algorithmic Contribution</badge>

---

## 三、Ouro 的负结果非常重要：目前的算法没有跨模型成立

我认为这部分不能轻描淡写。

Ouro 的实验实际上否定了我们之前几个比较自然的设想。

### 1. Ouro-1.4B：第一轮完整实验没有胜出

B=1 到 B=64，七个档位全部没有超过同轮最强投机基线。

| Batch | Forest 吞吐 | 相对最强基线 |
|---:|---:|---:|
| 1 | 36.103 | -3.63% |
| 2 | 69.118 | -4.69% |
| 4 | 113.379 | -17.71% |
| 8 | 215.774 | -14.97% |
| 16 | 398.426 | -12.39% |
| 32 | 692.265 | -6.78% |
| 64 | 1017.129 | -7.85% |

这说明最初的 Forest 配置并不适合直接迁移到 Ouro。<FileCite ref="turn2file0" line_range_start={147} line_range_end={161}/>

### 2. 后续几轮尝试也没有解决问题

这里的实验其实非常有价值，因为它们分别验证了几个假设。

| 尝试 | 实验结果 | 我的判断 |
|---|---|---|
| 加宽 Tree，N16/Q4 | B16/B32 明显退化 | 单纯增加候选数量不可取 |
| Linear Split | 比原 Unit Forest 略快，但仍不如 PackLoop | Forest 的管理和执行路径存在开销 |
| Relative Gap Top-2 | B1/B16/B64 全部退化 | 省掉 Softmax 不代表端到端更快 |
| 动态 R12 + Top-2 | 三个档位都没有胜过最强参考 | 简单 Depth–Breadth 联动尚未成立 |
| 精确 Sub-Margin | 减少少量计算，但吞吐没有改善 | 减少 Loop 行数不是充分条件 |

尤其是动态 R12 的结果：

| Batch | 在线联动 | 相对最强参考 |
|---:|---:|---:|
| 1 | 37.179 | 0.9158× |
| 16 | 475.696 | 0.8671× |
| 64 | 1432.926 | 0.9252× |

这说明目前的动态深度与宽度策略没有找到正确的计算收益区间。<FileCite ref="turn2file0" line_range_start={163} line_range_end={215}/>

### 3. Ouro-2.6B 也没有通过资格检查

B16：

- Forest Unit：270.613 tokens/s。
- PackLoop：326.310 tokens/s。

Forest 约为 PackLoop 的 82.93%。

B64 则在计时前因为 KV Pool 容量不足被拒绝，没有有效速度结果。<FileCite ref="turn2file0" line_range_start={240} line_range_end={276}/>

因此，当前不能说 Forest 已经在 Loop Transformer 上具有跨模型优势。

**现在的正面证据主要集中在 Huginn，而 Ouro 是明确的反例。**

这反而告诉我们，后面不能只设计一个依赖 Batch Size 的通用规则，而需要认真考虑不同模型的 Recurrent 计算结构、Coda 成本和 KV 管理方式。

## 四、我对目前核心思路的判断

我认为目前最大的研究问题不是 Forest 能不能跑，而是：

**Forest 的性能收益究竟来自全局调度，还是来自某些特定模型上的执行优化？**

这两个方向决定了论文应该怎么写。

### 1. 目前的 Forest 还没有完全实现我们最初设想的算法

我们最初想做的是：

- 每个 Request 有自己的 Tree。
- 根据各节点的置信度、剩余计算量和回滚成本，动态分配计算预算。
- 不同 Request 之间竞争有限的 GPU 资源。
- 根据负载动态决定 Tree 的宽度、深度和前瞻长度。

但当前实现实际上更接近：

**全局候选预算 + 活跃请求数分档 + 固定多深度 Readout。**

这已经有实际收益，但还没有充分体现我们最初想要的细粒度、请求感知的联合优化。

特别是 historical 面板中，请求具有相同的输入模式，因此异质请求之间的资源重分配机会有限。independent 面板更适合验证这一点。<FileCite ref="turn2file0" line_range_start={19} line_range_end={26}/>

### 2. Depth–Breadth 方向目前没有取得正面结果

这是另一个需要明确的地方。

我们之前提出：

- 预测不确定时，增加候选宽度。
- 预测尚未收敛时，等待更深的 Loop。
- 根据负载决定是否值得提前计算。

这个想法有合理的机制依据，但目前的 Ouro 实验没有验证它。

特别是：

- R12 Single 没有超过强基线。
- R12 Top2 没有超过强基线。
- 在线深度/宽度联动也没有胜出。
- Relative Gap 没有带来收益。
- 精确 Margin 虽然减少了少量实际计算，但吞吐没有提高。

所以我认为应该暂时停止继续尝试各种 R12、Top2、Margin 组合。<FileCite ref="turn2file0" line_range_start={179} line_range_end={237}/>

这里有一个重要认识：

**减少了计算量，不等于减少了执行时间；提高了预测质量，也不等于提高了 GPU 吞吐。**

PackLoop 在 Ouro 上就是一个很好的反例：它有时执行了更多 Row，却通过更好的执行组织获得了更高吞吐。<FileCite ref="turn2file0" line_range_start={246} line_range_end={258}/>

### 3. 当前缺少对 Huginn 正面结果的因果归因

这是我认为最应该优先解决的问题。

我们需要回答：

假设现在的 Huginn Forest 有 500 tokens/s 的吞吐，究竟有多少来自：

- Shared-Coda Cache？
- Quiet Metadata？
- N/Q 动态预算？
- 跨请求路径评分？
- Suffix 查询？
- 节点暂停和恢复？

目前没有足够的正交消融来回答这些问题。

如果 Shared-Coda Cache 本身是所有投机算法都能使用的公共优化，那么它也应该提供给 WaveFront、LoopFill、PackLoop 等基线。

否则我们比较的是：

一个经过特殊执行优化的 Forest，与一组没有获得同等优化机会的基线。

这不足以支撑算法贡献。

---

## 五、我认为目前最合理的研究主线

我建议暂时不要把论文主线定义为「Dynamic Depth–Breadth Forest」。

这个名字过早地把某个尚未成功的策略写进了核心贡献。

我更倾向于：

**Load-Aware Speculative Work Scheduling for Recurrent Language Models**

核心思想是：

> 在有限 GPU 计算和 KV 容量下，对多个请求的投机计算进行联合调度。调度器不只决定保留多少候选，而是根据请求状态、候选的未来可复用价值和实际执行成本，决定哪些投机工作值得继续推进。

我认为可以保留三个层次。

**第一层：Request-level Budget Allocation**

决定每个 Request 能获得多少投机预算。

当前已经有按活跃请求数切换 N/Q 的原型，下一步需要证明按请求实际状态分配是否更好。

---

**第二层：Speculation-level Allocation**

决定每个请求的哪些候选值得继续计算。

包括 Extend、Fork、Wait，以及暂停、恢复和淘汰。

---

**第三层：Execution-level Scheduling**

决定选择出来的工作怎样形成 GPU Batch。

需要考虑 Recurrent Depth、KV Layout、Coda 成本、Row 数量和实际 Batch 执行时间。

可以用一个统一目标表示：

\[
\max_{\mathcal A}
\frac{
\mathbb E[\text{未来可复用的正确计算量}]
}{
T_{\mathrm{batch}}(\mathcal A)
+\lambda M_{\mathrm{KV}}(\mathcal A)
}
\]

其中 \(\mathcal A\) 是当前选择的投机执行操作集合。

这里最重要的是分母不能使用简单的 FLOPs 或 Loop Pass 数量代替，应该尽量使用真实 Batch 的边际执行时间。

这个方向与我们之前讨论的 Rollback-Aware Scheduling、Global Speculation Forest 是一致的，也符合不训练新模型、以高负载 Serving 加速为目标的研究定位。<MemoryCite />

---

## 六、下一步实验应该怎么安排？

我建议重新调整优先级，不要继续横向扩展算法。

### P0：先把 Huginn 的正面结果拆清楚

<badge color="success">最高优先级</badge>

这是目前唯一已经有完整多档性能优势的模型。

建议做一个小规模正交消融：

| 实验 | Forest Policy | Shared Coda | Quiet Metadata |
|---|---|---|---|
| A | 原始 | 关闭 | 关闭 |
| B | 原始 | 开启 | 关闭 |
| C | 原始 | 关闭 | 开启 |
| D | 原始 | 开启 | 开启 |
| E | 全局预算 | 开启 | 开启 |
| F | 等配额 | 开启 | 开启 |

重点测 B16、B32、B64。

这样可以回答两个问题：

1. Shared Coda 和 Quiet Metadata 本身贡献多少？
2. 在相同执行底座上，Global Forest 是否比简单的等配额策略更好？

优先使用 independent workload，因为它更适合观察不同请求之间的资源分配。

### P1：真正验证跨请求预算分配

<badge color="success">高优先级</badge>

这里我建议不要再使用单纯的 A≤4、A≤8 规则作为最终策略。

做三个对照：

- Static Equal Budget：每个请求获得相同预算。
- Active-count Budget：当前已经实现的 N/Q 分档。
- Request-aware Budget：根据每个请求的预测信号、已完成计算和候选后缀价值，竞争一个全局预算。

重点是控制总预算相同。

我希望看到的不是 Request-aware 多用了更多计算后获得更高吞吐，而是：

**相同的 GPU 预算下，是否因为把资源给了更有价值的请求，而获得更多有效 Token。**

### P2：Huginn 的动态深度探索

先不要直接加入所有深度。

当前 R8/R16/R24 是已经运行的配置。下一步可以检查 R4：

- Shared-Coda 路由是否正确？
- 8-step 相位边界是否会造成 Prefix 补写？
- 是否需要额外 KV 初始化？
- R4 读出究竟减少了多少实际工作？

报告已经指出，R4 必须先验证这些条件，不能直接修改配置数字。<FileCite ref="turn2file0" line_range_start={317} line_range_end={320}/>

如果 R4 可以稳定工作，再研究是否能够根据请求状态在 R4、R8、R16、R24 之间选择。

### P3：Ouro 的原生 Gate 实验

这是我认为 Ouro 下一步最值得做的一个小实验。

不要再继续做通用 Logit Margin。

保留 R3 和完整 R4 Target，利用模型已经存在的 Native `early_exit_gate`：

- 在 R1/R2 Core 后观察 Gate。
- 决定是否执行中间词表 Readout。
- Threshold 0 作为 All-pass 对照。
- 0.1、0.5 作为预先设定的实验档位。
- 延后 Readout 时不能伪造 Token，也不能跳过完整 R4 Target。

这个实验尚未实现，但比继续尝试新的相对 Gap 公式更有依据。<FileCite ref="turn2file0" line_range_start={309} line_range_end={315}/>

### P4：正式 Online Serving

只有前面机制得到支持后，再投入完整的在线负载测试：

- Poisson Arrival。
- Bursty Arrival。
- 不同请求长度。
- 动态 Admission。
- P50/P95/P99。
- Goodput 和 GPU 利用率。

当前固定 Batch 的 64 次实验，不能代替真正的动态请求到达测试。

---

## 七、当前进度总评

我给目前的研究做一个阶段性评价：

| 维度 | 当前状态 | 判断 |
|---|---|---|
| 统一执行底座 | <badge color="success">已实现</badge> | 已具备继续研究的基础 |
| Global Forest | <badge color="success">已实现</badge> | 已有跨请求预算和状态管理 |
| Huginn 性能 | <badge color="success">正面结果</badge> | 值得重点推进 |
| Forest 贡献归因 | <badge color="warning">未完成</badge> | 当前最大问题 |
| Ouro 性能 | <badge color="danger">未通过</badge> | 需要模型特化或调整路线 |
| Depth–Breadth | <badge color="warning">未验证</badge> | 现有策略不成立 |
| 真正 Online Serving | <badge color="warning">待验证</badge> | 固定 Batch 不足以证明 |
| 跨模型泛化 | <badge color="warning">不足</badge> | 还不能形成通用结论 |
| 论文创新性 | <badge color="warning">尚未锁定</badge> | 需要机制与性能共同支撑 |

还有三个实验规范问题值得保持警惕：

1. 每组只计时一次，没有置信区间。小幅领先尤其需要独立确认。
2. PackLoop 的成本模型存在跨 GPU 转移和估计项，不能把它视为完全公平的最优实现。
3. 当前完整 64 组计划已经被多次用于开发，未来还需要未见输入上的确认实验。

这些并不否定已有结果，但决定了论文中可以做多强的结论。<FileCite ref="turn2file0" line_range_start={300} line_range_end={306}/>

## 八、最终建议：现在应该收敛，而不是继续发散

我认为我们目前已经有一个值得保留的研究成果：

**Huginn 上的负载感知 Forest 执行策略，已经在完整七档 Batch 面板中表现出相对现有投机基线的优势。**

但还没有形成一个足够清晰、跨模型成立的核心算法。

我建议接下来按这个顺序：

**下一阶段行动顺序**

1. 拆解 Huginn Shared-Coda、Quiet Metadata 和 Forest Policy 的独立贡献。

2. 证明 Global Budget 是否优于 Equal Budget。

3. 在 Huginn 上验证真正的请求感知深度/宽度分配。

4. 在 Ouro 上做一次 Native Gate 的最小机会实验。

5. 冻结一个候选算法，完成新的独立输入确认和在线 Serving 测试。

**我的最终判断：这个项目值得继续，但目前应该进入机制归因和研究主线收敛阶段，而不是继续增加策略。**

尤其不要因为 Huginn 的结果很好，就忽略 Ouro 的反例；也不要因为 Ouro 失败，就否定整个 Forest 方向。

真正有价值的论文应该解释清楚：为什么某些 Recurrent 模型、某些负载下，需要改变投机工作的宽度、深度和分配方式，以及这种改变如何转化成真实的 GPU 吞吐收益。

这一步如果做扎实，我们才算真正从「把已有投机算法组合起来」走到了「提出一种新的 Recurrent Speculative Serving 调度机制」。

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>1、Ouro如果有负结果，我们可以考虑只用Huggin和Raven，你可以看看其他论文用的哪些Raven模型；2、思路上、实验上思考一下后面怎么推进</strong></p></td></tr></tbody></table>

我认为可以考虑把研究范围收敛到 **Huginn + Raven 两类 Recurrent Transformer**，暂时不再把 Ouro 作为必须支持的主力模型。

但我不建议现在就彻底放弃 Ouro。更合理的定位是：

- Huginn：当前已经取得正面结果的主力模型。
- Raven：第二个需要重点验证的模型，用来检验算法能否跨模型成立。
- Ouro：保留为负结果和架构差异对照，不再投入大量算法调优。

这样做有两个好处：一是集中工程资源，二是避免为了追求模型覆盖面而不断牺牲研究深度。

我尤其希望接下来回答一个问题：

**我们的 Forest 优化究竟利用的是 Recurrent Transformer 的共性，还是 Huginn 特有的 Coda、KV 和执行结构？**

Raven 是验证这个问题的关键。

# 一、先给结论：我支持把主研究范围收敛到 Huginn + Raven

而且我认为这可能比继续坚持 Ouro 更合理。

原因不仅是 Ouro 的实验结果不好，更重要的是：**Huginn 和 Raven 在架构上具有更一致的研究设定，能够形成一个相对清晰的系统研究范围。**

它们都采用 Prelude–Recurrent–Coda（P/R/C）结构，完整循环深度都是 32：

- Huginn：Prelude 2 层、Recurrent Core 4 层、Coda 2 层。
- Raven-Llama：Prelude 4 层、Recurrent Core 6 层、Coda 4 层。
- Raven-OLMo：Prelude 4 层、Recurrent Core 6 层、Coda 4 层。
- Raven-TinyLlama：Prelude 4 层、Recurrent Core 8 层、Coda 4 层。

这样我们可以把论文的研究范围明确为：

**High-Concurrency Speculative Serving for 32-Step P/R/C Recurrent Transformers。**

这比声称支持所有 Loop Transformers 更准确，也能解释为什么我们暂时不把 Ouro 纳入核心实验：Ouro 是完整 Transformer Stack 循环四次的 Full-stack 架构，与 P/R/C 架构的执行、KV 和 Coda 成本结构不同。[WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2609.23033), [Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers](https://thelatestinai.com/papers/2609.34538?density=list), [LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.cnoctave.top/pdf/2610.21594#page=14)

## 1. Raven 有哪些模型？其他论文实际用了哪些？

目前值得考虑的 Raven 主要有三个。

*Illustration unavailable: Llama 3.2 language model architecture logo illustration*

**Raven-Llama-3.2**
<badge color="success">首选主力 Raven</badge>

约 1.38B 参数 · 32 Recurrences

- Checkpoint：`smcleish/Recurrent-Llama-3.2-train-recurrence-32`
- P/R/C：4 / 6 / 4
- 32K 上下文下每个 Loop 的 KV 约 0.375 GiB。
- 被 LoopSpec、LoopAhead、LoopSkim、LoopCache、CopyLoop、DAS 等工作使用。

---

*Illustration unavailable: Allen Institute OLMo 2 language model logo*

**Raven-OLMo-2-0425**
<badge color="info">第二主力 Raven</badge>

约 1.35B 参数 · 32 Recurrences

- Checkpoint：`smcleish/Recurrent-OLMo-2-0425-train-recurrence-32`
- P/R/C：4 / 6 / 4
- 32K 上下文下每个 Loop 的 KV 约 1.50 GiB。
- 被 LoopSpec、LoopAhead、LoopSkim、LoopCache 等工作使用。

---

*Illustration unavailable: TinyLlama language model illustration logo*

**Raven-TinyLlama-3T**
<badge>补充模型</badge>

约 0.84B 参数 · 32 Recurrences

- Checkpoint：`smcleish/Recurrent-TinyLlama-3T-train-recurrence-32`
- P/R/C：4 / 8 / 4
- 32K 上下文下每个 Loop 的 KV 约 0.25 GiB。
- 被 LoopSpec、LoopAhead、LoopSkim、LoopCache 等工作使用。
- 部分论文受到其 2,048 Token 原生上下文限制，MATH500、BBH 等实验并不完整。

上述参数和 KV 数据来自相关论文的模型配置及 LoopCache 的统一模型比较。[LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.cnoctave.top/pdf/2610.21594#page=14), [LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.24301#page=7), [Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers](https://thelatestinai.com/papers/2609.34538?density=list)

我建议的优先级是：

1. Raven-Llama：主要研究模型。
2. Raven-OLMo：验证跨模型和 KV 压力差异。
3. Raven-TinyLlama：最后用于小模型、高并发和内存容量补充实验。

这里有一个很值得注意的现象：

Raven-Llama 和 Raven-OLMo 参数量几乎相同，P/R/C 层数也相同，但 LoopCache 报告的 32K KV 占用相差四倍。

这使它们成为很好的配对实验：我们可以在近似模型规模、相同循环深度下，观察 Forest 对 KV 成本差异的适应能力。

## 二、逐篇论文的 Raven 模型覆盖情况

这里有一个重要区别：论文实际评测过的模型、代码支持的模型，以及只做了补充验证的模型，不应该混为一谈。

| 工作 | Raven 模型覆盖 | 对我们的价值 |
|---|---|---|
| <Entity value="LoopSpec" category="other" disambig="Loop Transformer speculative decoding"/> | Llama、OLMo、TinyLlama | 三种 Raven 都有实验，官方实现也支持三种 |
| <Entity value="LoopAhead" category="other" disambig="Learned lookahead drafter for looped transformers"/> (2610.21594) | Llama、OLMo、TinyLlama | 三种 Raven 都有实验，包含训练式 LAD |
| <Entity value="LoopSkim" category="other" disambig="Multi-depth speculative decoding"/> | Llama、OLMo、TinyLlama | 三种 Raven 都有实验 |
| <Entity value="LoopCache" category="other" disambig="Long-context recurrent KV optimization"/> | Llama、OLMo、TinyLlama | 三种 Raven 都有实验 |
| <Entity value="CopyLoop" category="other" disambig="Context-copy speculative decoding"/> | TinyLlama 主实验；Llama、OLMo 补充验证 | 三种都有一定参考数据 |
| <Entity value="DAS / DAS-Wave" category="other" disambig="Depth-asynchronous self-speculation"/> | 三种 Raven 均列入模型配置；重点对照包含 Llama | 很值得研究 Prefix KV 和成熟 V |
| <Entity value="WaveFront" category="other" disambig="Looped transformer wavefront decoding"/> | 没有 Raven 实验 | 需要我们移植到 Raven |
| <Entity value="LoopFill" category="other" disambig="Multi-token speculative tree decoding"/> | 没有 Raven 实验 | 需要我们移植到 Raven |
| <Entity value="PackLoop" category="other" disambig="Row-packed speculative decoding"/> | 没有 Raven 实验 | 需要我们移植到 Raven |

资料依据：LoopSpec 的模型和实验配置、LoopAhead 的 Checkpoint Table、LoopSkim 和 LoopCache 的模型列表，以及 CopyLoop、DAS 的实验设置。[Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers](https://thelatestinai.com/papers/2609.34538?density=list), [LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.cnoctave.top/pdf/2610.21594#page=14), [LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.24301#page=7), [LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](https://www.paperpeel.com/paper/2609.17184), [LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2611.19896), [CopyLoop: Fast Looped Transformer Decoding via Context Copying and Shallow Screening](https://arxiv.cnoctave.top/pdf/2610.38822#page=7), [WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2609.23033), [LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649#page=5), [PackLoop: Row-Packed Self-Speculative Decoding for Looped Language Models under Concurrency](https://arxiv.cnoctave.top/pdf/2611.30205#page=6)

有两点特别值得注意：

**第一，LoopSpec、LoopAhead、LoopSkim、LoopCache 已经在三个 Raven 上积累了相当多的实验结果。**

这意味着我们选择 Raven-Llama 和 Raven-OLMo，不会遇到完全没有强基线的问题。

**第二，WaveFront、LoopFill、PackLoop 恰好是我们最需要比较的执行和 Serving 基线，但它们原论文没有 Raven 结果。**

因此，这三项必须移植到我们的统一 Runtime，不能直接拿它们在 Ouro 或 Huginn 上的论文数字当作 Raven 对照。

### 一个特别值得补充的新工作

我还发现了一篇 11 月 29 日公开的论文：

<Entity value="Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers" category="other" disambig="arXiv 2611.40037 recurrent speculative decoding"/>。

它与之前的 LoopAhead（2610.21594，训练 LAD）不是同一篇工作。新工作使用 Early Bonus Logits、历史 N-gram 和紧凑 Draft Tree，采用 Block Wavefront 执行，不需要训练额外 Draft Model。[Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers](https://thelatestinai.com/papers/2611.40037)

尤其值得关注的是它做了并发 Serving 实验：

| 模型 | 4 Clients | 8 Clients |
|---|---:|---:|
| Huginn | 1.77× | 1.15× |
| Raven-Llama | 4.11× | 2.30× |
| Raven-OLMo | 3.24× | 1.82× |
| Raven-TinyLlama | 4.52× | 2.49× |

相对同等 Client 数量下的 Batched AR；来自该论文自己的硬件和实验协议，不能与我们的吞吐结果直接比较。

这组结果很值得注意：同样是 32 次循环，Huginn 和不同 Raven 模型的 Serving 加速表现存在明显差异。

我建议把这篇论文加入我们的强相关工作列表，特别是其并发调度、Tree 组织和多 Token Block 执行部分。[Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers](https://thelatestinai.com/papers/2611.40037)

---

# 三、研究思路上，我建议进行一次主线收敛

结合目前的正负实验，我认为应该暂时停止继续扩展各种 Margin、Top-K 和动态 R12 组合。

现在已经有足够多的证据告诉我们：这些局部机制未必能转化为吞吐收益。

我建议把研究问题收敛为：

**Load-aware Global Speculative Work Scheduling for Recurrent Transformers。**

核心不是发明一个新的 Draft 算法，而是研究：

> 当多个请求同时存在不同深度、不同计算进度、不同预测质量的投机工作时，如何在有限 GPU 资源下决定哪些工作应该继续执行，以及如何组织这些工作以获得最高的有效 Token 吞吐？

我认为这个问题有三个层次。

## 1. 第一层：从 Request Budget 转向 Request Workload

当前 Forest 已经实现了根据活跃请求数调整 N/Q：

- A≤4：N16/Q4。
- 5≤A≤8：N12/Q4。
- A>8：N3/Q0。

这实际上说明了一个重要问题：

随着负载升高，我们不应该继续给每个请求维持大量投机工作。

但是目前的规则主要依赖活跃请求数，并没有真正利用请求之间的差异。

下一步我希望我们研究：

- Request A 已经有很长的正确候选路径，是否应该优先推进？
- Request B 的候选质量很差，是否应该暂缓？
- Request C 有一个已经完成大量 Loop 的 Shadow Branch，是否值得保留？
- Request D 只有一个很短的高置信度候选，是否应该立即执行？

这就从固定预算分配变成了异质 Workload Allocation。

我建议先不增加新的预测模型，继续使用已有的 Readout、候选状态、计算进度和请求信息。

## 2. 第二层：从 Tree Score 转向实际执行价值

这是我认为最重要的算法问题。

我们之前主要使用路径分数：

\[
s(v)=\prod_{u\in path(v)}w(u)
\]

它能够衡量一条路径的相对优先级，但不等于实际计算价值。

一个节点可能有很高的概率，却需要从头执行 32 次 Loop。

另一个节点概率稍低，却已经完成了 24 次 Loop，而且后面有一条较长的可复用后缀。

我建议进一步研究：

\[
U(v)=
\frac{
P(v\text{被最终采用})
\cdot C_{\text{reusable}}(v)
}{
C_{\text{future}}(v)
}
\]

这里：

- \(P(v\text{被采用})\)：节点的条件生存概率。
- \(C_{\text{reusable}}\)：被接受后能够保留的计算。
- \(C_{\text{future}}\)：继续推进它需要的额外计算。

不过，这个公式还不能直接当作最终算法。

特别是已完成的计算属于沉没成本，不能再次算作未来收益。我们应该真正比较的是不同调度动作的未来增量收益：

\[
\Delta U(a)=
\frac{
\mathbb E[\text{新增可提交 Token}]
}{
\Delta T_{\text{GPU}}(a)
}
\]

而且 \(\Delta T_{\text{GPU}}\) 应该是当前 Batch 中增加这项工作后的实际边际时间，不是简单的 Loop FLOPs。

这也是为什么 PackLoop 值得作为强基线：它已经证明物理 Row 的执行成本能够改变最优投机策略。

## 3. 第三层：将逻辑 Forest 和物理 GPU Batch 联合起来

我建议明确区分：

- Logical Forest：每个请求有哪些候选路径。
- Recurrent Work Queue：哪些节点等待执行。
- Physical Batch：哪些节点真正一起进入 GPU。

例如：

**Global Forest → GPU Execution**
<grid columns={2} gap={2}>
<grid-item>

**Request A**

Tree A

<badge color="success">R16 Ready</badge>

</grid-item>
<grid-item>

**Request B**

Tree B

<badge color="info">R8 Ready</badge>

</grid-item>
<grid-item>

**Request C**

Tree C

<badge>R16 Paused</badge>

</grid-item>
<grid-item>

**Request D**

Tree D

<badge color="success">R8 Ready</badge>

</grid-item>
</grid>

<icon name="arrow-down" color="secondary"/>

**Global Work Scheduler**

依赖合法性 + 预算 + KV 兼容性 + 边际执行成本

<icon name="arrow-down" color="secondary"/>

**Physical GPU Batch**

合并兼容的 Request × Loop × Position

这里的核心是：逻辑上属于不同 Tree 的节点，物理上可能可以共同执行。

我认为这比继续改进单棵 Tree 的评分公式更有系统研究价值。

---

# 四、实验上怎么推进：我建议分四个阶段

## P0：先在 Raven-Llama 上验证当前 Forest

<badge color="success">最高优先级</badge>

不要马上增加算法。

直接把目前 Huginn 上成功的配置迁移到 Raven-Llama：

- 相同的 ForestController。
- 相同的 N/Q 负载规则。
- 相同的 R8/R16/R24。
- 相同的 State 管理。
- 相同的预算和统计口径。

先做 B=1/4/8/16/32/64 的小规模测试。

目的不是立即取得领先，而是回答：

**Huginn 上的收益能不能自然迁移到另一个 32-loop P/R/C 模型？**

同时测量 Raven 的：

1. Prelude 耗时。
2. 单次 Recurrent Core 耗时。
3. Coda / Readout 耗时。
4. KV Read/Write 流量。
5. 不同 Loop 深度下的 Batch Shape 时间。
6. Shared-Coda 和 Quiet Metadata 的收益。

尤其需要关注 Coda。Raven 的 Coda 有四层，而 Huginn 是两层。不能假设 Huginn 上的共享 Coda 优化能够原样迁移。

**P0 的验收条件：**

- AR 正确性通过。
- 当前 Forest 能够运行。
- State / KV 生命周期正确。
- 至少获得一条完整的 Raven 吞吐曲线。

## P1：建立真正公平的 Raven Baseline

我建议先实现以下七种：

| 优先级 | Baseline | Raven 适配情况 |
|---|---|---|
| 必须 | AR | 已有统一底座 |
| 必须 | LoopSpec | 官方支持三种 Raven |
| 必须 | WaveFront | 需要移植 |
| 必须 | CopyLoop | 有 Raven 相关实验 |
| 必须 | LoopCache | 有三种 Raven 实验 |
| 必须 | PackLoop | 需要移植 |
| 必须 | 当前 Forest | 已有实现 |

再增加：

- LoopSkim：检验多深度检查。
- LoopFill：检验多来源 Tree。
- DAS-Wave：检验成熟 KV 和并行 Refinement。
- Meet the Future Halfway：重点检验近期的多 Token Block 和并发调度设计。

LoopAhead 2610.21594 的 LAD 需要训练；考虑到我们不训练新模型的研究约束，可以把它放在第二梯队，优先使用可获得的原始模型和现成 Drafter 工件，不要为了复现它而让自己的主线变成训练工作。

### 参数怎么选？

不要盲目给每种方法做大规模 Sweep。

先沿用论文配置，再用少量独立 Calibration Prompt 做模型级调优。

例如：

| 方法 | Raven 初始参考配置 |
|---|---|
| LoopSpec | d1=2、d2=8 |
| LoopAhead | Llama/OLMo：4/8；Tiny：2/8 |
| CopyLoop | \(d_s=4,K=6\) |
| DAS | d=4 |
| LoopSkim | 使用论文 Raven 的多深度检查配置 |
| LoopCache | 原论文 M1/M2/M3 |
| WaveFront | 对 d=2/4/8 做小规模校准 |

这些是已有论文的起点，不是我们预先认定的最优配置。[Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers](https://thelatestinai.com/papers/2609.34538?density=list), [LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2611.19896), [GitHub - kaist-flexml-lab/loopspec: Pipelined Self-Speculative Decoding for Looped Transformer](https://github.com/kaist-flexml-lab/loopspec), [LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.cnoctave.top/pdf/2610.21594#page=14), [CopyLoop: Fast Looped Transformer Decoding via Context Copying and Shallow Screening](https://arxiv.cnoctave.top/pdf/2610.38822#page=7)

## P2：对 Huginn + Raven 做 Forest 归因实验

<badge color="success">论文贡献的关键验证</badge>

这是目前最缺少的一步。

我建议只保留六组：

| 实验 | 策略 | 目的 |
|---|---|---|
| A | AR | 性能下界 |
| B | 最强单请求投机策略 | 单请求基线 |
| C | Equal Budget Forest | 全局管理但不做异质分配 |
| D | Active-count Forest | 当前最佳规则 |
| E | Request-aware Forest | 根据每个请求的实际状态分配 |
| F | Full Forest + Execution Optimization | 完整方法 |

注意：Shared-Coda、Quiet Metadata 等公共执行优化，应该尽可能对所有适用方法开放，再单独做消融。不能让 Forest 独享一套底层优化。

我尤其希望看到：

\[
\text{Request-aware Forest}
>
\text{Equal Budget Forest}
\]

并且是在相同的总预算和相同执行底座下。

如果这一点成立，我们才真正证明了跨请求联合资源分配的价值。

另外要保留两种 Workload：

- Historical：用于与已有实验保持一致。
- Independent：不同请求的输入、长度和投机状态存在真实差异。

如果只有 Historical 有收益，而 Independent 没有收益，就不能把结果解释成异质请求的全局资源分配。

## P3：真正进入动态负载 Serving

这是最终必须完成的部分。

目前的固定 Batch 实验能够说明并发规模对性能的影响，但还没有充分说明请求持续到达时调度器如何工作。

建议：

| 场景 | 测试方式 |
|---|---|
| 稳态 | Poisson Arrival |
| 突发 | Bursty Arrival |
| 负载变化 | 低负载 → 高负载 → 低负载 |
| 请求异质性 | 短请求、长请求、不同 Prefix 长度混合 |

测量：

- Goodput。
- P50/P95/P99 E2E Latency。
- Queue Waiting Time。
- TPOT。
- GPU Utilization。
- 每个 Request 获得的 Recurrent Work。
- 无效计算比例。

这里我希望重点观察一个现象：

**当负载突然升高时，Forest 能不能及时收缩低价值投机工作，把 GPU 资源交给其他请求；负载下降时，又能不能恢复投机力度？**

这才是动态 Serving 的真正价值。

---

# 五、我认为下一步最值得探索的两个新方向

这里我不建议一下子同时推进。

### 方向 A：从活跃请求数预算转向边际计算成本预算

当前的 N/Q 是根据 A 分档。

但相同的 A，不一定意味着相同的 GPU 计算压力。

例如：

- 16 个短上下文请求。
- 16 个 32K 长上下文请求。

它们的 KV 读取成本和 Attention 开销可能完全不同。

所以可以进一步考虑：

\[
B_{\mathrm{spec}}=
f(A,\text{KV Cost},\text{Recurrent Progress})
\]

这里不需要学习模型。

只需要建立一个离线测量的执行时间数据库，记录不同：

- Batch Size。
- KV Length。
- Loop Depth。
- WorkItem 数量。
- Row Layout。

下的实际执行时间。

这与你之前研究的 Optimus 式 Runtime Cost Database 非常契合。

### 方向 B：把 Rollback Risk 引入全局调度，但不增加额外预测模型

我们之前讨论过 Shadow Branch。

我认为暂时不要直接做复杂的 Primary/Shadow/Dormant 全套状态机。

先做一个极简版本：

- 每个请求最多保留一个备用分支。
- 只有当早期错误可能导致大量后续计算失效时，才给它预算。
- 备用分支只计算到一个有限的 Loop 深度。
- 目标 Root 完成验证后，决定是否继续推进备用分支。
- 已经完成的计算必须能够正确复用。

但要注意：LoopSpec 已经有第二 Proposal，LoopAhead 已经有 Suspend/Resume。因此真正的新贡献不能只是增加一个备用分支。

应该证明：

**在多请求竞争下，按照回滚风险动态分配备用分支的计算深度，比固定双 Proposal 或 LoopFill Top-N 更有效。**

我把这个方向排在方向 A 之后，因为目前我们还没有完成 Forest 全局预算的因果归因。

---

# 六、我建议的最终研究推进顺序

**接下来四个里程碑**

1. **M1：Raven-Llama 移植**

直接迁移 Huginn 的当前成功 Forest 配置，完成 AR 和基线验证。

2. **M2：跨模型归因**

Huginn + Raven-Llama + Raven-OLMo，验证 Shared-Coda、Quiet Metadata、Equal Budget、Global Budget 的独立贡献。

3. **M3：动态负载调度**

将简单的活跃请求数规则升级为考虑 KV 和实际 GPU 边际成本的预算管理。

4. **M4：Online Serving**

在 SGLang 上完成真实请求到达、突发负载和 P99 延迟测试，冻结最终论文算法。

我建议 TinyLlama 放在 M4 的补充泛化实验，而不是现在就增加第三套 Raven 主力开发环境。

---

# 七、最后，我对这项工作的判断

我认为现在应该明确接受三个事实：

1. **Ouro 不再是主力研究模型。** 保留它的负结果作为架构范围的证据，不继续花费大量时间调参。
2. **Huginn 已经给出正面系统结果，但算法贡献尚未归因。** 这必须通过 Equal Budget、Active-count 和 Request-aware 的公平消融解决。
3. **Raven 是接下来决定论文能否成立的关键。** 尤其是 Raven-Llama 和 Raven-OLMo，它们提供了比单纯增加 Huginn 实验规模更有价值的跨模型验证。

我认为最重要的不是再提出一种复杂的 Forest 评分函数，而是先验证：

**同一套全局投机工作调度机制，能否在 Huginn、Raven-Llama 和 Raven-OLMo 这三个 32-loop P/R/C 模型上，稳定地超过充分调优的单请求投机和 Row-based Serving 基线。**

如果成立，我们就可以将论文定位为一个针对 Recurrent Transformer 的高并发 Serving 系统工作。

如果只有 Huginn 成立，而 Raven 不成立，则需要进一步判断是不是 Huginn 的 Shared-Coda 和执行结构带来了特殊优势，而不能直接宣称通用的 Global Forest。

**我最建议你现在立即启动的任务只有一个：将当前 Huginn 的 Forest 原封不动迁移到 Raven-Llama-3.2，先跑通 AR、LoopSpec、WaveFront、PackLoop 和当前 Forest 的小规模同机对照。**

先拿到这条曲线，再决定下一步算法应该往哪里走。不要再同时开发新的 Margin、Top-K、R12 或 Shadow 机制。

这样可以最快判断我们现在的正面结果究竟是 Huginn 特化，还是一个能够跨 P/R/C 模型成立的系统机会。<MemoryCite />

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>我们的方法和LoopFill关系大吗</strong></p></td></tr></tbody></table>

**关系比较大，而且我认为这是目前论文定位中必须正面处理的问题。**

但需要区分两个层次：

- **算法机制上：我们的 Forest 与 LoopFill 有较强的继承关系。**
- **优化问题上：我们希望解决的问题与 LoopFill 不完全相同。**

我甚至认为，如果现在直接把我们的工作描述为「Global Speculation Forest」，然后强调多请求 Tree、路径评分和 Top-N 剪枝，很容易被审稿人认为是把 LoopFill 的单请求 Tree 扩展到了 Batch 维度。

真正需要证明的不是我们也有一片 Forest，而是：

**当 GPU 资源有限、多个 Request 同时竞争 Recurrent 计算时，跨请求联合分配投机计算，能否获得单请求 Tree 优化无法获得的收益？**

## 二、逐项比较：我们的 Forest 和 LoopFill 到底重合在哪里？

先看 LoopFill 已经完成的工作。

### 1. LoopFill 本身已经不只是单请求的简单 Tree

这是一个很容易低估的地方。

LoopFill 实际上已经包含：

1. 每个 Request 维护一棵独立的 Draft Tree。
2. 使用 Local Suffix Tree 和 Global Suffix Tree 获取历史续写。
3. 使用 Shallow Loop Top-K 扩展候选。
4. 两种 Draft Source 进入同一棵树，相同节点合并。
5. 使用路径概率与 Suffix Frequency 的乘积计算 Path Score。
6. 每个 Loop Step 执行 Top-N 节点选择。
7. 不同 Request、不同 Loop 深度的节点放入共享 Block 执行。
8. Root 完成 Full-depth 后，将正确 Child 提升为 Root，复用已经完成的计算。

尤其是第 5、6、7 点，与我们当前的实现关系非常大。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649#page=3), [LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649#page=4)

还有一个特别重要的事实：

**LoopFill 已经考虑了不同请求争抢 GPU 计算资源的问题。**

论文明确指出，每个 Draft Node 都会占用 Batched Block 的执行资源，废弃节点会挤占其他 Request 的计算预算。

它也专门实验了 N 对不同 Batch Size 的影响：Huginn 上 N 从 16 增加到 64，B=1 时速度提高 19.5%，但 B=16 时端到端吞吐下降 43%。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2611.19649)

所以，我们不能把「高负载时不能给每个请求固定大量节点」作为完全新的发现。

### 2. 真正的区别在哪里？

我把两者放在同一个表格里。

| 维度 | LoopFill | 当前 Global Forest |
|---|---|---|
| 逻辑结构 | 每个 Request 一棵 Tree | 每个 Request 一棵 Tree，组成 Forest |
| Draft 来源 | Suffix + Shallow | Copy/Suffix + Recurrent Readout |
| 节点合并 | 同一 Parent、同一 Token 合并 | 有对应的候选管理机制 |
| 节点评分 | Path Score | 路径分数及候选优先级 |
| 节点剪枝 | 每请求 Top-N | 跨请求全局预算选择 |
| Root 优先级 | Root 必须推进 | 明确保障每请求精确 Root |
| 跨请求执行 | 共享 Block Batch | Global Work Allocation |
| 负载适应 | N 根据硬件和 Workload 调整 | 根据活跃请求数切换 N/Q |
| 执行约束 | Recurrent Batch | 祖先依赖、Loop Depth、KV 可见性 |
| 暂停恢复 | 主要是剪枝和 Root Promotion | 保留暂停节点进度，支持恢复 |
| 优化目标 | 单请求投机效率和整体吞吐 | 多请求有限 GPU 资源下的联合收益 |

LoopFill 的 N 是每请求的候选节点预算；我们的研究希望进一步引入跨请求共享的候选执行预算。

这才是两者最重要的区别。

但是，我们目前的实现还有一个不足：当前成功配置主要根据活跃请求数分档，并没有完整实现基于每个 Request 的预测质量和未来计算价值的动态分配。<FileCite ref="turn2file0" line_range_start={46} line_range_end={60}/>

---

## 三、我认为有一个概念必须彻底区分：Global Suffix Tree 和 Global Speculation Forest

这两个名字很容易混淆。

**LoopFill：Global Suffix Tree**

全局共享的是历史 Token 续写信息。

**Completed Requests**

历史输出构建 Suffix Index

<icon name="arrow-down" color="secondary"/>

**Global Suffix Lookup**

向各个 Request 提供候选 Token

*它解决候选从哪里来。*

---

**我们的目标：Global Speculation Forest**

全局共享的是有限的投机计算预算。

<grid columns={3} gap={1}>
{#each ["Tree A","Tree B","Tree C"] as x}
<grid-item>

{x}

*独立状态*

</grid-item>
{/each}
</grid>
<icon name="arrow-down" color="secondary"/>

**Global Work Scheduler**

竞争计算预算、决定节点推进优先级

*它解决哪些候选值得计算。*

LoopFill 的 Global Suffix Tree 甚至已经利用了其他已完成请求的输出，但它并没有因此实现跨请求的投机计算预算联合分配。[LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.cnoctave.top/pdf/2611.19649#page=3)

因此，我们的研究应该聚焦于第二个问题。

---

## 四、目前的区别足够支撑论文吗？

我的判断：**目前还不够，但存在一条明确的改进路径。**

如果我们只是做下面这些事情：

- 把每个请求的 Tree 放到一个 Forest 中。
- 对所有节点按 Path Score 排序。
- 全局保留 Top-N。
- 根据 Batch Size 缩小 N。

那么我认为创新性比较有限。

原因是：

1. LoopFill 已经有 Path Score。
2. LoopFill 已经有 Top-N。
3. LoopFill 已经在多个请求之间进行共享 Block 执行。
4. LoopFill 已经指出每请求 N 应该考虑硬件和 Workload。
5. 从每请求 Top-N 改成跨请求 Top-N，本身更像一个自然的调度扩展。

这不意味着它不能成为系统论文，但我们需要更深一层的机制。

### 我建议把差异推进到：Global Utility-based Scheduling

我认为我们不应该继续使用 LoopFill 的 Path Score 直接决定跨请求资源分配。

这里有一个值得深入的问题：

**LoopFill 的 Path Score 主要用于同一个 Request 内部的候选排序，它不一定能够直接比较不同 Request 的节点价值。**

例如：

- Request A 的节点 Path Score 为 0.8。
- Request B 的节点 Path Score 为 0.6。

我们不能直接认为 A 比 B 值得执行。

因为两者可能有不同的：

- 祖先路径长度。
- Suffix Frequency 分布。
- 已完成 Loop 数量。
- KV Context Length。
- 后续可复用计算量。
- 实际 GPU 执行成本。

Path Score 也不是节点最终被接受的概率。

所以我建议把调度对象从 Node 改成 **Execution Action**。

一个 Action 不仅仅是「执行节点 A」，而是：

- 推进节点 A 一个 Loop。
- 扩展节点 A 的下一个候选。
- 创建节点 A 的备用分支。
- 暂停节点 A。
- 恢复节点 A。
- 让某个 Request 的 Root 优先完成。

然后定义：

\[
U(a)=
\frac{
\mathbb E[\text{新增可提交 Token}]
}{
\Delta T_{\mathrm{GPU}}(a)
}
\]

这里的分母是执行该 Action 对当前 Batch 的真实边际时间。

分子则考虑：
- 候选路径的条件存活概率。
- 已有计算进度。
- 后续可复用的计算。
- 如果不执行，未来可能失去的推进机会。

这样就不再是简单地挑选最高分节点，而是从不同请求的投机工作中选择最有价值的执行操作。

这才是我认为我们应该与 LoopFill 拉开差距的地方。

---

## 五、我建议立刻做的四组实验

不要马上实现新的复杂 Utility 模型。先证明全局调度本身是否有效。

<badge color="info">A：LoopFill Reproduction</badge>
**每请求独立 Top-N**

保持 LoopFill 的 Tree Construction、Path Score 和每请求 N。

---

<badge color="info">B：Global Equal Budget</badge>
**全局总预算，平均分配**

每个请求得到相同数量的节点，但所有请求共享一个总预算。

---

<badge color="success">C：Global Score Budget</badge>
**全局 Path Score 排序**

保证每个 Request 的 Root 推进，其余预算由所有请求的候选竞争。

---

<badge color="success">D：Global Utility Scheduling</badge>
**考虑计算价值和实际执行成本**

在 C 的基础上，引入节点进度、路径存活概率和 GPU 边际成本。

四组实验必须满足：

- 相同的 Draft Sources。
- 相同的 Tree Construction。
- 相同的完整 Target。
- 相同的总候选计算预算。
- 相同的 GPU Executor 和 KV 管理。
- 相同的请求输入及到达序列。

特别是 A 和 C：

A 是每请求 Top-N，C 是跨请求 Global Top-N。

如果 C 不能稳定超过 A，那么仅仅把 LoopFill 的预算从 per-request 改成 global，很可能不足以成为论文贡献。

### 必须增加两种 Workload

| Workload | 请求特征 | 验证目标 |
|---|---|---|
| Homogeneous | 所有请求长度和候选质量接近 | 看全局分配是否有额外开销 |
| Heterogeneous | 请求长度、置信度、后缀命中和剩余工作不同 | 看全局分配是否真正产生收益 |

还需要做 Dynamic Arrival：请求持续进入和离开，不能只使用静态 Batch。

我尤其希望看到这样的结果：

<Chart content={{"chartType":"bar","meta":{"title":"目标实验：相同预算下的调度收益","description":"以下为待测量的示意数据，非实测结果。"},"xKey":"method","series":[{"dataKey":"throughput","label":"Committed Tokens/s","valueSuffix":"%"}],"data":[{"method":"LoopFill","throughput":100},{"method":"Equal","throughput":103},{"method":"Global Score","throughput":112},{"method":"Utility","throughput":125}]}}/>

如果在异质请求和动态负载下，D 明显超过 A、B、C，且在 Homogeneous 下不会明显退化，我们就有了比较清晰的研究贡献。

---

## 六、最终定位建议

我建议暂时不要把论文描述为：

「我们提出了一种新的 Speculative Forest。」

因为 LoopFill 已经完成了很大一部分单请求 Tree 的设计。

我更建议：

**Batch-Level Speculative Work Scheduling for Recurrent Transformers**

核心区别是：

| 层次 | LoopFill | 我们希望提出的工作 |
|---|---|---|
| 候选生成 | Multi-source Draft | 沿用已有 Draft Sources |
| Tree 组织 | Per-request Tree | Per-request Tree |
| Tree 内剪枝 | Path Score + Top-N | 可以沿用 |
| 请求间分配 | 每请求候选预算 | 共享预算、联合选择 |
| 执行代价 | 主要依赖节点预算及批处理 | 实际 GPU 边际时间 |
| 动态负载 | 调整 per-request N | 在线重新分配执行工作 |
| 优化目标 | 提高投机解码效率 | 最大化整个 Batch 的有效 Token 吞吐 |

**我的结论是：我们的底层算法与 LoopFill 的关系很大，不能回避；但我们的目标可以与 LoopFill 有实质区别。**

而且我认为现在最重要的不是继续优化 Tree Construction，也不是发明新的 Draft Source。

应该先把 LoopFill 当作一个强大的、可以复用的 Per-request Speculation Engine，然后研究一个它没有解决充分的问题：

**在多个请求共享有限 Recurrent 计算资源时，如何决定每个请求的投机工作应该获得多少资源，以及什么时候应该停止继续投资？**

这才是我们最值得争取的论文贡献。

<table style="border-collapse:collapse;border:0;width:auto;max-width:100%;margin:0 0 16px"><tbody><tr><td style="border:0;border-radius:8px;padding:10px 16px 2px;text-align:left;background:rgba(59,130,246,.15)"><p style="margin:0 0 8px"><strong>我们的最终目标是论文，思考一下应该怎么做，实验和尝试思路的优先级是什么，根据我们这两轮的判断，总结一个详实的md文档。注意，我们的是要以论文为目标。</strong></p></td></tr></tbody></table>

我认为这份论文规划需要比前面两轮讨论再收紧一步。尤其是我重新核对了最新的 **Meet the Future Halfway（arXiv:2611.40037）**：它已经做了动态 Tree Admission、候选预算控制、Block Wavefront 和并发 Serving。它是我们必须正面比较的最新工作，而不能只把 LoopFill 当作主要竞争者。[Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers](https://arxiv.org/html/2611.40037)

因此，我会把文档的核心判断定为：

**不再以提出一棵更好的投机树为目标，而是以解决多个 Recurrent Request 共享 GPU 时的投机计算资源分配问题为论文主线。**

我们要证明的不是 Forest 比 Tree 好，而是：

1. 每请求独立的 Tree Budget 在异质负载下存在资源分配缺陷。
2. 仅有候选概率和节点数量不足以衡量实际执行价值。
3. 联合考虑候选生存概率、Recurrent Progress、KV 状态和 GPU Batch 边际成本，能够提高整体有效吞吐。
4. 这种优势在真正的共享 Serving Runtime 中成立，而不只是静态 Batch 或多个独立模型副本并发。

下面的文档会将已有结果、论文差异、核心假设、实验优先级和停止条件分开，避免把尚未证明的机制写成既定贡献。

<icon name="file-ms-word" size="2xl" color="secondary"/>

**论文研究规划与实验优先级**

Markdown · 约 40 KB · 2026-12-05

<badge color="success">已生成</badge>

[下载完整研究规划文档](files/005-下载完整研究规划文档.bin)

### 文档中的关键决策

1. **模型收敛：** Huginn + Raven-Llama + Raven-OLMo，TinyLlama 补充，Ouro 暂时退出主线。
2. **论文定位：** 从 Global Speculation Forest 转向 Batch-Level Speculative Work Scheduling。
3. **竞争关系：** 正面区分 LoopFill 的 Per-request Tree、PackLoop 的 Row Admission，以及 MFH 的 Yield-based Tree Admission。
4. **算法方向：** 从 Node Ranking 转向 Execution-Action Scheduling，联合考虑可提交价值和 GPU 边际执行成本。
5. **实验优先级：** 先做 MFH 代码审查、Raven-Llama 迁移和 Huginn 因果归因，再做全局预算对照，最后进入在线 Serving。
6. **论文验收：** 明确 Go/No-Go 条件，避免不断叠加没有实际吞吐收益的调度机制。

特别强调一点：MFH (2611.40037) 已经做了相当多的 Tree Admission 和并发优化。它的并发实验使用 MPS 下的独立模型副本，这与我们希望研究的共享 Recurrent Runtime 仍有区别，但必须先审查代码确认边界。[Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers](https://arxiv.org/html/2611.40037)

**我希望我们接下来的研究始终围绕一个标准：每一轮实验都应该帮助建立论文中的一个明确论点，而不是仅仅让当前系统多一个功能。**

最终要证明的是：在真正的多请求共享 GPU Serving 中，我们的联合投机工作调度，比充分调优的现有方法更有效。<MemoryCite />
