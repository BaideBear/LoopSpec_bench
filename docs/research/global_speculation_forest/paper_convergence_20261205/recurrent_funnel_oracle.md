# 循环漏斗（Recurrent Funnel）：中段行压缩的 Oracle 与设计裁决

日期：2026-12-10（14:50 更新，修正了 padding 污染）。状态：oracle 已测，
主设计已定：**在浅层判定处精确截断（k=0），不做 margin**。
对象：LoopMax 1-block 的深验证阶段；H800 GPU 5；Huginn-3.5B；
B64、512 输出、64 条 GSM8K prompt。

## 0. 背景与裁决

BLD（预算阶梯）被判定为“缝合”：高负载段退化为静态 1-block LoopMax，
copy 档在 512 输出下不可行（deterministic runtime KV arena 耗尽），
控制律本质是 B≤4/B≥8 的查表。W8 的全局收窄也已证伪（见 §3）。

新的主线：**只保留 block 单原语，在 32 层循环内部做行压缩**——
16-token 宽起草、浅层 8 loop 判定、按每个 lane 的 `match+1` 精确丢掉
本轮不可能提交的后缀行、只让存活行跑完剩余 24 loop。这是单张量内的
行级漏斗，不是请求级 cohort，也不是多动作拼接。

## 1. 关键测量：浅层 match 几乎等于最终接受

**注意：早先记录的直方图（均值 6.87、26% zero-match）是 padding 污染**。
那次日志按 graph size 记录了 `entry.match[0]`，把未激活的 padding lane
（match=0）也算进去了；请求陆续结束后 padding 占比升高，制造了
“26% 零匹配”的假象。

用 depth=1、只统计 live lane（`match[0]` 与 `accepted[:n]` 逐 lane 配对，
3190 个 lane-round）重新测：

| 指标 | 数值 |
|---|---:|
| 浅层 match 均值 | **9.17 / 15** |
| 最终接受 token 均值 | **10.41** |
| gap = final − (match+1) 均值 | **0.24** |
| gap p10 / p50 / p90 | 0 / 0 / 1 |

也就是说，**8 loop 的浅层 readout 已经能预测 32 loop 的最终接受，平均只差
0.24 个 token**。浅层判定不是弱预测器，而是几乎精确的判定器。这直接改变
了压缩的设计：不需要 margin，按 `match+1` 精确截断即可。

## 2. Oracle：k 扫描（每 lane 保留 match+1+k 行）

每轮成本（每 lane）：浅层 `8 × 16 = 128` loop-rows（不变）+ 深阶段
`24 × rows_kept`；每轮接受 `min(final, rows_kept)`。用 3190 个 live 配对
直接算总和比（tok / loop-rows），基线为 rows=16、接受 10.41：

| k（额外保留行） | 平均保留行 | 平均接受 token | 相对基线 |
|---:|---:|---:|---:|
| **0** | **10.17** | **9.87** | **+30.4%** |
| 1 | 10.88 | 10.00 | +26.3% |
| 2 | 11.55 | 10.09 | +22.4% |
| 3 | 12.17 | 10.15 | +18.8% |
| 4 | 12.73 | 10.21 | +15.8% |
| 5 | 13.22 | 10.25 | +13.2% |
| 8 | 14.46 | 10.35 | +7.2% |

**k=0 最优**：多保留一行要付 24 loop-rows，只能换回 ≤0.15 个 token，
不划算。精确截断只损失 0.54 token/轮（10.41→9.87，5%），却把深阶段行数
从 16 砍到 10.17（−36%）。

浅层判定本身有成本：depth=1 强制计算 verdict 的诊断 run 是 876.18 tok/s，
基线 900.38（−2.7%）。所以压缩后的预期吞吐 ≈ `876 × 1.304 ≈ 1140 tok/s`
（对 AR 215.65 ≈ **5.3×**，基线 4.18×）。这是 oracle 上界，实际要扣掉
gather/桶对齐/图启动的开销。

## 3. 旁证：全局收窄 W=8 是负的

同 server、同 prompt、`LOOPMAX_WIDTH=8`（块宽 8，depth=1）：
**780.44 tok/s**，比 W=16 的 900.38 慢 **13.3%**；接受率 0.86/7。
原因：满匹配 lane 每轮只拿 8 token，轮数翻倍，per-round 固定开销吃掉
行节省。**收窄 draft 宽度是死路；压缩保留 16 宽 draft，只砍深阶段的行。**

## 4. 正确性

在浅层 `match` 处截断是 **greedy-safe** 的：被丢掉的行是本轮浅层判定
已经偏离的行，`verify_packed` 本来就不会提交它们；下一轮从 boundary token
重新起草、重新验证。压缩只会“少接受几个全深可能接受的 token”
（实测平均 0.54 个/轮），不会改变已提交 token 的 argmax 性质，也不会在
KV 留空洞（`ChainStage` 的 `cut/gap` 本来就按每 lane 的 keep 数跳槽）。

## 5. 实现要点（LoopMax 1-block 路径）

1. `_front` 在 depth=1 时也计算浅层 verdict（`_verdict(0, ...)`），
   读回 `match[0]`（n 个 int）；
2. `rows_kept = min(match + 1, width)`，构造 gather 索引：收集存活行的
   `carried` 隐状态、行号、prefix、KV slot 到紧凑缓冲；
3. 深阶段按桶捕获（如 128/256/384/512/768/1024 行），运行时选 ≥ 存活数的桶；
4. `finishes[0]` 在紧凑 batch 上跑，`limit` 设为每 lane 的 rows_kept；
5. `verify_packed` 输出每 lane 的 token；lane 顺序不变；
6. KV 只写存活行，`kv_allocated_len` 按实际提交推进。

## 6. Kill criteria

- 实现后 B64 1-block 增益 < 10%（< 990 tok/s）：停止压缩主线，回到其他方向；
- 增益 ≥ 20%（≥ 1080 tok/s）且 token 对齐 AR：进入漏斗 + 跨负载验证，
  目标 B64 ≥ 1100（对 AR ≥ 5.1×）；
- 任何非 kernel 漂移的 token 不一致：立即回滚。

## 7. 数据

- 干净 joint：`loopmax-margin-20261210/joint-b64.txt`（3190 对
  `match accepted`）、`results/joint-b64.json`（876.18 tok/s，含 verdict 开销）；
- 旁证：W8 `results/w8-b64-bench.json`（780.44 tok/s）；
- 对照：W16 1-block 900.38、2-block 846.33、AR 215.65；
- 旧直方图 `evidence/serve-loopmax-b64-hist.log` 保留，但已标注 padding 污染，
  不再作为结论依据。
