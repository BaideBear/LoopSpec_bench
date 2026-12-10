# 论文大纲：Load-Priced Speculative Depth for Looped Transformers

状态：提纲（2026-12-10）。基于 Huginn-3.5B / LoopMax / 单卡 H800 的完整证据。

## 一句话主张

循环模型的投机解码，**预算分配的正确粒度是“整轮（round）”，不是请求**；
在整轮粒度上唯一稳定为正的旋钮是**深度**，且深度必须由**真实活跃 lane 数**
定价：`n≤4 → 2 block，否则 1 block`。

## 贡献

1. **首个 looped transformer 投机服务的系统性测量**：B1–B64 的深度包络、
   对 SGLang AR 的 14.1×→4.2× 加速曲线、KV 池对有效并发的封顶
   （512 输出 ~23 lane、128 输出 ~34–45 lane）、~32 lane 的算力饱和点。
2. **负载定价深度**：一条阈值在 B1–B64 全程贴合每负载最优深度；
   相对静态 2-block 在 B8 收回 17%，B16–B64 收回 4–6%；3 block 更差。
3. **负空间**：per-request room（+0.45%）、cohort 拆分（−3.4%）、
   宽度收窄 W8（−13.3%）、host 侧中段压缩（23 lane −1%、40 lane +0.2%）
   全部无效；解释为“分配粒度必须等于执行粒度”+ FA3 的 q padding +
   每轮 host/bind 开销。
4. **KV 层约束**：FP8 KV 被插件拒绝、前缀共享被 request-owned KV 挡住；
   因此“更高 lane 数”的算法在当前 runtime 不可测。

## 实验表

| 图 | 内容 |
|---|---|
| Fig 1 | 深度包络：1/2 block 在 B1–B64 的交叉（B4→B8） |
| Fig 2 | 自适应 cap vs 静态 2-block（B8 +17%，B16–B64 +4–6%） |
| Fig 3 | 对 SGLang AR 的加速随负载衰减（14.1×→4.2×） |
| Fig 4 | 负空间柱状图（room/cohort/W8/compaction） |
| Fig 5 | 128 输出并发扫描：~32 lane 饱和；KV 池 18,911 token |
| Table 1 | 浅层 match vs 最终接受（gap 0.24），支撑“浅层判定≈精确” |

## 诚实边界

- 单模型（Huginn）、单卡；Ouro 的 drafter 未在磁盘且网络不可达，未测；
- cap 策略是一行阈值，novelty 主要在“粒度论证 + 负空间 + KV/算力刻画”，
  不在机制本身；
- 高负载主张受限于 KV 池与算力饱和，不能声称 B64 有大幅调度收益。

## 若要把 novelty 做厚，需要（按性价比）

1. Ouro-1.4B 复现同一包络（证明跨模型族）；
2. 设备侧压缩 + 去掉 FA3 q padding（把 +30% oracle 变成实测）；
3. KV 层（FP8/CoW）解锁更高 lane 数，再谈高负载调度。
