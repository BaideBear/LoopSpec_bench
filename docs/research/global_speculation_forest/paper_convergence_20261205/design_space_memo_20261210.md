# 设计空间备忘录：调度层已穷尽，瓶颈在 KV 层

日期：2026-12-10。范围：Huginn-3.5B / LoopMax / SGLang 0.5.23 / 单卡 H800。
目的：在连续负结果之后，给出“还能往哪走”的证据化判断。

## 1. 已测结果一览

### 正结果（可复现）

| 结论 | 证据 |
|---|---|
| B1–B4 用 2 block | B1 212.61 vs 147.44（+44%）；B4 539.48 vs 433.58（+24%） |
| B8 起用 1 block | B8 752.70 vs 627.66（+20%）；B16 797 vs 768；B32 881 vs 841；B64 900 vs 846 |
| 对 SGLang AR 的加速 | B1 14.1×，B8 7.2×，B32 4.9×，B64 4.2×（1-block） |
| 浅层 match 几乎等于最终接受 | B64 joint：match 9.17/15，final 10.41，gap 0.24 |

### 负结果（同一批 prompt/卡/协议）

| 做法 | 结果 |
|---|---|
| 全局收窄 W=8 | 780.44 vs 900.38（−13.3%） |
| per-request `room` 掩码 | 766.80 vs 763.33（+0.45%，噪声内） |
| 真 cohort 拆分 | 737.5 vs 763.3（−3.4%） |
| 中段行压缩（host 侧，23 lane） | 892.65 vs 900.38（−1%） |
| 中段行压缩（host 侧，34–42 lane） | 554.0 vs 553.8（+0.2%） |
| copy-run 价格 | 只在 copy 家族内 +15–28%；512 输出下 copy-vs-block 因 KV arena 无法测，推断输给 block |
| 在线存活率估计 | B8 负，B64 持平 |
| prompt 级静态价格 | 无区分度 |
| re-ranker 切换 / 保护剪枝 | 恢复率 0；B64 −2.11% |

## 2. 为什么调度层全部中性：KV 池把 lane 数锁死

- 512 输出：KV 池 18,911 token，每请求 ~800 token → **有效 lane ~23**；
- 128 输出：每请求 ~420 token → **有效 lane ~34–42**；
- 之前所有 “B64” 数字都是**提交并发 64、有效 lane ~23**；B32/B64 吞吐接近是 KV 封顶，不是调度器不 batch。

KV 层是硬约束：

- `--kv-cache-dtype fp8_e5m2` 被 LoopMax 直接拒绝：
  `LOOPMAX needs unquantized BF16 KV and --page-size 1`；
- drafter 的 `kv_planes()` 强制 `buf.dtype == BF16`，自定义 `attend_blocks`
  kernel 直接读 BF16 KV 视图，FP8 需要改 kernel（反量化 + scale/layout）；
- `--disable-radix-cache` + request-owned KV 使 229/319 token（71.6%）的
  公共前缀无法共享；CoW/refcount KV 才能做。

## 3. 判断

**在当前 runtime 里，任何“按轮改变图形状/行数”的调度算法都到不了
能产生收益的 lane 数**：23–42 lane 时，每轮只有 3–10 ms，host 同步、
bind、graph 切换、FA3 q padding 的开销与行节省同量级。压缩的 +30% oracle
是 64 lane / 1024 行的账，而这个 workload 在单卡 H800 + BF16 KV 下到不了。

因此：

- 想保住“高负载打败所有 baseline”的论文主张 → **必须做 KV 层**；
- 不做 KV 层 → 只能把主张缩到低/中负载（B1–B8），novelty 不足。

## 4. 两条可选路径

### 路径 A：FP8 KV（推荐先做）

- 改动：`target.py` 的 BF16 检查、`drafter.py::kv_planes` 的 dtype 断言、
  `huginn_drafter.attend_blocks` 的 KV 读取（FP8 反量化或让 FA3 直接吃 FP8）；
- 收益：KV 池约 2× → 有效 lane 23→45（512 输出），高负载吞吐预计 +10–20%，
  并让压缩/深度控制重新有测试空间；
- 风险：drafter kernel 的 FP8 路径是自定义 Triton，工作量大；精度漂移需
  逐 token 对齐 AR（kernel 漂移可接受）；
- 工作量：3–5 天。

### 路径 B：CoW 前缀共享

- 改动：KV pool 的 block 级 refcount/CoW，LoopMax 的 `kv_allocated_len`、
  slot map、`_bind` 全部要支持共享前缀；
- 收益：71.6% prompt 共享 → 每请求 KV 从 ~800 降到 ~600（512 输出），
  lane 23→31（+37%），吞吐预计 +5–10%；
- 风险：LoopMax 的 request-owned 设计改动面大；
- 工作量：5–7 天。

## 5. 建议

先做 **路径 A（FP8 KV）**：它是唯一能在 1 周内把 lane 数翻倍、且与现有
深度/压缩实验直接叠加的杠杆。做完后重测 B32/B64 的 1/2 block 与压缩：
- 若高负载吞吐提升 ≥15% 且压缩转正 → 论文主线成立（KV 压缩 + 负载定价投机）；
- 若提升 <10% → 说明 KV 不是唯一瓶颈，应停止这条线，重新定题。
