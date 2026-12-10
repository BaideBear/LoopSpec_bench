# 草稿：Load-Priced Speculative Depth for Looped Transformers

状态：v0.1 初稿（2026-12-10）。所有数字来自 Huginn-3.5B / LoopMax / 单卡 H800
的实测；未测项在 §7 明确标注。

## Abstract

Looped transformers 用共享权重反复执行同一组层，投机解码可以把一次
全深度验证摊到 16–32 个 token 上，单请求相对 AR 有 14× 的加速。但在
serving 中，这个优势随并发迅速衰减。我们在 SGLang 上系统测量了
Looped 投机解码的负载行为，发现三个事实：(1) 最优投机深度随活跃
lane 数翻转——4 lane 以下 2 block 最好，8 lane 以上 1 block 最好，
3 block 在任何负载都更差；(2) 更细的预算分配（per-request 掩码、
请求 cohort 拆分、块宽收窄、浅层判定后的行压缩）全部中性或负；
(3) 有效并发被 KV 池封顶（512 输出 ~23 lane），且吞吐在 ~32 lane
已经算力饱和。基于这些事实，我们给出一个只按真实活跃 lane 数定价的
深度策略：`n≤4 → 2 block，否则 1 block`，它在 B1–B64 全程贴合每负载
最优深度，相对静态 2-block 在 B8 收回 17%，B16–B64 收回 4–6%。
我们认为，对 looped 投机服务而言，“预算分配粒度 = 执行粒度”比任何
更细的调度机制都重要。

## 1. Introduction

Looped transformer（Huginn、Ouro）把同一组层重复 R 次（R=4 或 32），
参数量小但每 token 的计算/访存是普通模型的 R 倍。LoopMax 的洞察是：
用目标模型自身的浅层循环（8/32）做 block 级起草与门控，再把多个
16-token block 一次性送进全深度验证，从而把一次昂贵验证摊到 16–32
个 token 上。单请求下这能把 AR 的 15 tok/s 推到 212 tok/s（14×）。

但 serving 的目标不是单请求延迟，而是给定 KV/算力预算下的吞吐。
本文要回答：**在真实并发下，投机深度应该由什么决定？更细的预算
分配能不能赢？** 我们在 SGLang 0.5.23 + LoopMax 插件上做了完整的
负载扫描与机制消融，结论是：分配粒度必须等于执行粒度；在整轮粒度上，
唯一稳定为正的旋钮是深度，且深度只需由活跃 lane 数定价。

## 2. Background and Testbed

- 目标：Huginn-3.5B（R=32），单卡 H800 80GB，BF16，context 4096，
  page size 1，FA3。
- 基线：SGLang AR（同 server 配置）；LoopMax 1/2 block；CopyLoop 家族
  只在自身价格消融中使用。
- 负载：GSM8K few-shot，64 条 prompt（公共前缀 229 token / 平均 319），
  输出 512（主协议）或 128（并发扫描）。
- 指标：输出 token/s；所有投机路径逐 token 对齐同卡 AR（贪心）。

关键口径：**“B64”指提交并发，不是活跃 lane**。KV 池在 mem 0.72 下
只有 18,911 token；512 输出每请求 ~800 token，实际活跃 lane ~23；
128 输出 ~420 token，活跃 lane ~34–45。

## 3. The Depth Envelope

| Batch(提交) | AR | 2 block | 1 block | 胜者 |
|---:|---:|---:|---:|---|
| 1 | 15.04 | **212.61**（solo） | 147.44 | 2 |
| 4 | — | **539.48** | 433.58 | 2 |
| 8 | 104.33 | 627.66 | **752.70** | 1 |
| 16 | — | 768.36 | **797.07** | 1 |
| 32 | 180.17 | 840.50 | **881.39** | 1 |
| 64 | 215.65 | 846.33 | **900.38** | 1 |

（上表为 mem 0.60；mem 0.72 下 1-block 在 B32/B64 为 931/1004，
2-block 为 874/960，结论不变。）

翻转发生在 B4–B8：低负载是 memory-bound，多算一倍 token 几乎不增加
耗时；B8 起进入 compute-bound，第二块的行成本超过它带来的接受收益。
3 block 在 B1/B2/B4 分别只有 147.6/266/440，比 2 block 低 17–20%，
所以深度阶梯上限是 2。

![Depth envelope](figures/fig1_depth_envelope.svg){width=6.2in}

## 4. Load-Priced Depth

策略只有一行：

```python
depth_cap = 2 if n <= 4 else 1          # n = 本轮真实活跃 lane 数
depths = [min(self.depth, depth_cap, remaining // 16, ...) for ...]
```

结果（mem 0.72，512 输出，每档两次）：

| B | cap | 静态 2 block | 增益 |
|---:|---:|---:|---:|
| 8 | 748.9 / 763.1 | 632.2 / 660.5 | +17.0% |
| 16 | 797.4 / 810.2 | 755.6 / 782.9 | +4.5% |
| 32 | 928.0 / 934.8 | 901.5 / 847.0 | +6.5% |
| 64 | 1019.3 / 989.0 | 963.4 / 955.7 | +4.6% |

阈值以上 cap 就是静态 1-block，所以它没有牺牲高负载；阈值以下保留
2 block 的低负载优势。B1 的 round 路径是 184.5，solo 路径 212.6，
路径派发是正交的工程问题。

![Adaptive cap vs static 2 blocks](figures/fig2_adaptive_cap.svg){width=6.2in}

## 5. The Negative Space: Why Finer Allocation Fails

同一批 prompt/卡/协议：

| 机制 | 结果 | 解释 |
|---|---|---|
| per-request `room` 掩码 | 766.8 vs 763.3（+0.45%） | 只改提交，不改行 |
| 真 cohort 拆分 | 737.5 vs 763.3（−3.4%） | 两个 cohort 各付 front/finish，深 finish 行不共享 |
| 块宽 W=8 | 780.4 vs 900.4（−13.3%） | 满匹配 lane 每轮只拿 8 token，轮数翻倍 |
| host 侧中段压缩（23 lane） | 892.7 vs 900.4（−1%） | host 同步/bind + FA3 q padding 抵消行节省 |
| host 侧中段压缩（40 lane） | 554.0 vs 553.8（+0.2%） | 同上 |

共同点：**只要不改变每轮真正执行的行数/图形状，分配就是无效的；
一旦改变图形状，切换/绑定/填充的开销又抵消收益**。在 23–42 lane 时
一轮只有 3–10 ms，这个开销与行节省同量级。由此得到设计原则：
预算分配粒度 = 执行粒度；在本 runtime 中，执行粒度就是整轮。

![Negative space](figures/fig4_negative_space.svg){width=6.2in}

## 6. KV and Compute Limits

- 512 输出、mem 0.72：KV 池 18,911 token → 活跃 lane ~23；

![Saturation](figures/fig3_saturation.svg){width=6.2in}

- 128 输出：活跃 lane 34–45；提交并发扫描
  8/16/24/32/48/64 → 397/446/506/547/529/547 tok/s，
  **~32 lane 算力饱和**；
- 因此 512 输出的 KV 上限（23）只比饱和点（32）低 ~4% 的吞吐，
  扩大 KV（FP8/前缀共享）对吞吐帮助有限；
- FP8 KV 被插件拒绝（`LOOPMAX needs unquantized BF16 KV`）；
  前缀共享被 request-owned KV + `--disable-radix-cache` 挡住。
  高 lane 数的算法在当前 runtime 不可测。

## 7. Limitations

- 单模型（Huginn）、单卡；Ouro-1.4B/2.6B 的 LoopMax drafter 未在本地且
  网络不可达，跨模型族验证缺失；
- cap 是一行阈值，机制 novelty 薄；本文的贡献主要在测量、粒度论证与
  负空间，而不是一个新解码结构；
- 高负载主张受 KV/算力饱和限制，不能声称 B64 有大幅调度收益；
- 128 输出的并发扫描是提交并发，活跃 lane 由 KV 决定。

## 8. What Would Thicken the Contribution

1. Ouro-1.4B 上复现同一深度包络（跨模型族）；
2. 设备侧压缩 + 取消 FA3 q padding，把 +30% oracle 变成实测；
3. KV 层（FP8 或 CoW 前缀共享）解锁更高 lane 数，再谈高负载调度。

## 9. Conclusion

Looped 投机解码的 serving 预算问题，不是“如何把预算分得更细”，而是
“在执行粒度上按负载定价”。一条 `n≤4 → 2 block` 的阈值就能追踪
B1–B64 的深度包络；更细的分配机制在这个 runtime 里全部被证明无效。
希望这个负空间与测量方法能约束后续的 looped serving 设计。
