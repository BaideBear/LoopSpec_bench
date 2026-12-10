# 预算阶梯解码（Budget Ladder Decoding, BLD）——基座算法设计 v0.1

日期：2026-12-10。状态：设计稿，等待 cohort/copy/跨模型实验裁决。
适用范围：looped transformer（Huginn R=32、Ouro R=4）的 SGLang serving；
单卡 H800（n33 GPU 5）；目标模型权重冻结；贪心解码、token 无损。

> **2026-12-10 更新：本稿已被 `recurrent_funnel_oracle.md` 取代。**
> B64 浅层 match 直方图显示 26% 的 lane-round 是 0 匹配、20% 满匹配，
> copy rung 在 512 输出下不可行（KV arena 耗尽），控制律退化为静态查表。
> 主线改为“循环漏斗”：block 单原语 + 浅层判定后中段行压缩。

## 0. 一句话

**每一轮，整批只选一个投机档位（rung）**：AR / copy-k / 1×16 block /
2×16 block；档位由“当前行价格”和“这批请求的接受率分布”决定；
执行始终是一条 dense packed graph。分配粒度 = 执行粒度。

## 1. 目标与约束

目标：给负载均衡器一个**随负载自动选工作点**的算法底座，而不是给每个
部署写死一组投机参数。负载从 B1 到 B64 变化时，同一套策略应当追踪每个
负载上的最优点。

约束：

- 只改调度/执行，不改目标模型权重，不训练新网络（drafter 可外挂）；
- 与 SGLang 0.5.23 的 scheduler/worker 兼容，复用其 batching、KV 池、
  CUDA graph、FA3；
- 贪心路径 token 必须与 AR 一致（kernel 精度导致的 top-1 并列漂移单独标注）；
- 单卡 80GB，KV 与 graph capture 共享显存。

非目标：不是新的 drafter 结构；不是树解码；不是学习型策略。

## 2. 证据基础（H800，Huginn-3.5B，512 输出，同 prompt）

### 2.1 深度随负载翻转，且一直翻到 B64

| Batch | SGLang AR | LoopMax 2 block | LoopMax 1 block | 最优 | 对 AR |
|---:|---:|---:|---:|---|---:|
| 1 | 15.04 | **212.61** | 147.44 | 2 block | 14.14× |
| 4 | — | **539.48** | 433.58 | 2 block | — |
| 8 | 104.33 | 627.66 | **752.70** | 1 block | 7.21× |
| 16 | — | 768.36 | **797.07** | 1 block | — |
| 32 | 180.17 | 840.50 | **881.39** | 1 block | 4.89× |
| 64 | 215.65 | 846.33 | **900.38** | 1 block | 4.18× |

B1→B4 需要 2 block（B1 快 +44.2%、B4 +24.4%），B8 起 1 block 反超（+19.9%），
到 B64 仍领先 6.4%。2-block 在 B32→B64 饱和（+0.7%），1-block 还在涨
（+2.2%），AR 涨得最快（+19.7%）。**对 AR 的加速从 14.1× 衰减到 4.2×，
衰减本身就是预算分配要抢回的空间。**

### 2.2 更细的分配全部失败

B8，同一 server 配置：

| 做法 | tok/s | 相对全局 cap |
|---|---:|---:|
| 默认 2 block | 627.66 | −17.8% |
| 纯 1 block | 752.70 | −1.4% |
| 全局 cap（n≤4 才 2 block） | 763.33 | — |
| per-request `room`（按接受率掩码） | 766.80 | +0.45% |
| 真 cohort 拆分（0.80 阈值，4 次稳定中位） | 737.5 | **−3.4%** |

cohort 拆分输在固定开销：两个 cohort 各跑一次 front/finish，长链
cohort 的 finish 仍按 2×16 行算，短 cohort 再跑 1×16 行，总 finish 行数
比整批 1 block 多 50%；每轮图 replay 从 2 次变 4 次。**省下的行 < 拆分的
固定开销。**

### 2.3 动作长度也随负载变化（copy 家族，H800，128 输出）

| Batch | 固定 6 | price 0.25 | price 0.50 | 最优 |
|---:|---:|---:|---:|---|
| 1 | **49.84** | 48.58 | 44.85 | 固定 6 |
| 8 | 181.80 | **185.63** | 178.86 | 0.25 |
| 32 | 386.52 | 430.84 | **444.39** | 0.50 |
| 64 | 458.12 | 537.54 | **587.86** | 0.50 |

价格 0.50 在 B64 比固定 6 快 28.3%，代价是串行 step 从 62,376 增到
68,464。**收益来自一个标量价格，不需要逐节点的复杂状态机。**

注意：copy 的 587.86 是 128 输出、deterministic runtime 的口径，不能直接
和 LoopMax 的 512 输出比；同一协议的 copy-vs-block 对照（E1b）还没做。

### 2.4 在线估计不可靠

- `copyloop_online`（按浅层存活率在线更新长度）B8 为 180.39，低于静态
  0.25 的 186.66；B64 仅持平（582.57 vs 576.69）。
- prompt 级静态价格没有区分度：B64 两个冻结组所有请求都落到 0.50。
- re-ranker 切换恢复率为 0；保护性剪枝 B64 −2.11%。

## 3. 设计原则

- **P1 分配粒度 = 执行粒度。** 在 n≤16，资源真正被消耗的单位是“整轮
  packed graph”，不是单个请求。任何不改变图形状的 per-request 决定都
  只是改变提交（room +0.45%）；强行切图（cohort）反而更慢（−3.4%）。
- **P2 价格是负载的函数，不是在线估计。** 用离线标定的单调价格表
  λ(n, KV slack)，加滞回；不用逐步更新的存活率。
- **P3 动作要跨粒度。** block 是粗档（16 token，摊薄验证），copy 是细档
  （3–8 token，draft 近乎免费）。只有粗档时，预算只能 0/16/32 跳变；
  只有细档时，低负载摊不薄验证。两者合起来才能连续调预算。
- **P4 深度翻转是结构性的。** B4→B8 的翻转由 memory-bound → compute-bound
  决定，不是噪声；控制器必须显式建模，不能靠一个全局常数。

## 4. 算法定义

### 4.1 状态

每个 running request i 维护：

- `rate_i`：历史接受率 `accepted_tokens / proposed_tokens`（lifetime 或
  EMA，α=0.2）；只用于 batch 级价值判断，不直接分配；
- `gate_i`：上一轮浅层 gate 的 match 数（LoopMax 路径）；
- `remaining_i`：剩余输出预算 / context 余量。

全局状态：活跃 lane 数 `n`、KV 余量 `kv_slack`、当前 rung、滞回计数。

### 4.2 Rung 集合

| Rung | 每 lane 行数 | 每轮 token | 作用 |
|---|---:|---:|---|
| R0 AR | 1 | 1 | 安全档：KV 紧张 / 接受率崩 / context 边界 |
| R1 COPY(k) | k（3–8） | k | 细粒度档：高负载、draft 免费 |
| R2 BLOCK1 | 16 + 验证 | ~10–15 | 主力档：B8–B64 的最优静态点 |
| R3 BLOCK2 | 32 + 深验证 | ~20–30 | 低负载档：n≤4 |

R4（3–4 block）在 B1 有理论空间，但未测，默认关闭。

### 4.3 成本与价值

成本用“行”计：R0 = n，R1 = n·k，R2 = 16n + finish 开销，
R3 = 32n + 深 finish 开销（实测 B8 的 R3 比 R2 慢 19.9%，即多出的
16n 行在 compute-bound 区不值）。

价值用“期望接受 token”计：

- R2→R3 的增量 `V = Σ_i Δ_i`，`Δ_i` 由 `rate_i` 和 gate 通过情况估计；
- R2→R1 的比较用 copy 的存活表：`E[copy tokens] / k`；
- R0 是兜底，不参与收益比较。

### 4.4 每轮决策

```python
def choose_rung(n, kv_slack, rates, prev):
    lam = PRICE[bucket(n, kv_slack)]          # tokens per row 阈值
    # 1) 低/中负载：BLOCK1 vs BLOCK2
    if n <= N_DEEP_MAX:                        # 实测 B4 以下
        m = count(rate >= THETA_GATE)          # 只用于估值，不切 cohort
        V = sum(delta_block2(rate) for rate >= THETA_GATE)
        C = BLOCK_WIDTH * m + FINISH_OVERHEAD * m
        if V / max(C, 1) >= lam and hysteresis(prev, "BLOCK2"):
            return ("BLOCK", 2)
        return ("BLOCK", 1)
    # 2) 高负载：默认 BLOCK1；copy 只有在其价值密度胜出时才启用
    if copy_density(rates, lam) > block_density(rates, lam):
        return ("COPY", copy_length(lam))
    return ("BLOCK", 1)
```

默认价格表（由 §2 的实测翻转点得到）：

| n | 默认 rung | 说明 |
|---|---|---|
| 1–4 | BLOCK2 | B1 +44.2%，B4 +24.4% |
| 5–16 | BLOCK1 | B8 +19.9%，B16 +3.7% |
| 17–64 | BLOCK1（copy 待 E1b） | B32 +4.9%，B64 +6.4% |
| KV 紧张 / 接受率 < 阈值 | COPY / AR | 兜底 |

### 4.5 滞回

- 只在价值连续 `T=2` 轮越过阈值（或每 4 轮重估一次）时切换 rung；
- 切换阈值带 10% 死区，避免在翻转点附近抖动；
- 理由：在线估计噪声大（§2.4），且换 rung 意味着换图/换形状。

### 4.6 执行与 fallback

- 每个 rung 对应一组预捕获的 dense graph；整批一个形状，按 LANES 桶
  padding；
- 不做 per-request cohort（n≤16 已证明亏）；n≥32 的二 cohort 拆分留作
  开放问题；
- KV reserve 失败或图不可用时，按 R3→R2→R1→R0 降档，不允许直接落到
  eager 报错；
- 每轮结束把 `accepted/proposed`、gate 统计写回 `rate_i`。

### 4.7 正确性不变量

- 贪心路径的 committed token 必须等于同进程 AR 的 argmax；
- rung 切换不得改变已提交的 KV 布局（沿用 request-owned KV 扩展）；
- OOM/降档只影响本轮投机深度，不影响输出序列。

## 5. Draft 基座

**block drafter（粗档）**：浅层 loop 的 16-token 并行起草 + 浅层因果
gate + 保留浅层状态的全深验证（LoopMax 的三段式）。第一版直接用
LoopMax-Huginn 的公开 adapter 作为 block 原语；后续用目标模型自身的
浅层 loop 做 self-draft 消融，证明调度收益与 drafter 无关。

**copy tail（细档）**：沿目标模型自身的 loop 轨迹复制后续预测
（CopyLoop 原语），draft 阶段几乎零成本，验证成本为 k 行。

基座刻意“没有新网络”：novelty 在控制器和动作集合，不在神经网络。
这样也避免和 LoopMax 的 drafter 训练贡献重叠。

## 6. 与 baseline 的差异 / novelty

| Baseline | 它的工作点 | 我们多出来的 |
|---|---|---|
| LoopMax | 静态 `LOOPMAX_BLOCKS`（默认 2）+ 半 lane gate | 每轮按价格选 1/2 block；高负载可退 copy/AR |
| LoopFill | 每请求固定 Top-N 树 | 不做树；链式 block 摊薄验证；预算旋钮是深度 |
| CopyLoop | 固定 copy 长度 | copy 只是一档；低负载由 block 接管 |
| LoopSpec | 固定 lookahead 配置 | 同一 SGLang 底座，但预算由控制器持有 |
| PackLoop | 布局/打包优化 | 正交，可直接吸收 |

可写的三条贡献：

1. **跨动作的统一行价格**：16-token block 与 k-token copy 用同一本账，
   这是所有 baseline 都没有的；
2. **分配粒度 = 执行粒度**：用 room/cohort 两个负结果证明“细粒度分配
   不改变行就无效，改变图就亏”，把调度与执行 co-design 讲清楚；
3. **单策略跨 B1–B64 的包络**：静态 baseline 各自钉在一个 rung 上，
   我们追踪每个负载的最优点。

不是什么：不是新 drafter；不是新树；不是学习型策略。

## 7. 校准流程

1. 对每个模型族（Huginn R=32、Ouro R=4）跑静态扫描：
   n ∈ {1,2,4,8,16,32,64} × {AR, COPY-k, BLOCK1, BLOCK2}；
2. 记录吞吐、γ、每 token 行数、串行 step 数；
3. 取每个 n 的胜者，得到单调 rung 表；翻转点前后各留一档死区；
4. 把“多一行值多少 token”拟合成 λ(n)（或直接用胜者表）；
5. 冻结表，运行时只读 n 和 kv_slack；每 4 轮允许一次重估。

## 8. 实验矩阵与验收

| 编号 | 内容 | 验收 |
|---|---|---|
| E1 | ladder vs 每负载最优静态 rung（同 prompt/卡） | 每个 n ≥ 最优静态；n≥32 ≥ +3% |
| E1b | 512 输出下 COPY vs BLOCK1（B32/B64） | 决定高负载档位，必须同协议 |
| E2 | 包络：ladder vs LoopMax/LoopFill/CopyLoop/AR | 每个 n ≥ max(baselines) |
| E3 | 消融：去 copy 档 / 去价格（固定 rung）/ 去滞回 / cohort 负对照 | 每个组件有正贡献或明确无效 |
| E4 | Ouro-1.4B 迁移（R=4，重标定） | 翻转点移动但包络成立 |
| E5 | 正确性：token 对齐 AR，kernel 漂移单独统计 | 无非 kernel 不一致 |

## 9. 已知负结果（不要重走）

- per-request `room`：+0.45%（只改提交，不改行）；
- 真 cohort 拆分：−3.4%（固定开销 > 行节省）；
- 在线存活率估计：B8 负、B64 持平；
- prompt 级静态价格：无区分度；
- re-ranker 切换：恢复率 0；
- 保护性剪枝：B64 −2.11%；
- 跨 batch 森林置信度剪枝：无正收益。

## 10. 开放问题与风险

- **E1b 是生死题**：如果 512 输出下 copy 在高负载也赢不了 BLOCK1，
  高负载段就只是“1-block LoopMax + 换档”，novelty 会变薄；
- n≥32 的二 cohort 拆分未测（固定开销可能被更大的 cohort 摊薄）；
- KV slack 还没进价格表（长 context 下可能主导）；
- Ouro R=4 的翻转点未知；
- 对“每负载调优过的 LoopMax”，B8 目前只赢 ~2%（767 vs 753），
  在噪声边缘；包络必须靠高负载段拉开。

## 11. 数据与代码位置

- 深度/负载证据：`docs/research/global_speculation_forest/experiments/20261210-loopmax-reproduction/`
- copy 价格证据：`docs/research/global_speculation_forest/experiments/20261210-adaptive-copy-smoke/`
- 统一预算模块：`bench/recurrent/speculation_budget.py`
- cohort 负结果补丁：`scripts/apply_loopmax_cohort_patch.py`
- 原始运行：n33 `/data0/gs/LoopSpec_bench_H800_20261205/loopmax-20261210/results/`
