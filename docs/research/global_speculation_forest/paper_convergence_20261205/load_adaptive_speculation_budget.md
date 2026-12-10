# Load-Adaptive Speculation Depth：从两条曲线收敛出的算法底座

日期：2026-12-10。状态：机制设计 + 初版实现 + 单卡证据；不是最终 SOTA 声明。

## 主张

**投机深度不应该是一个全局常数，而应该是当前并发下每增加一行能换回多少可提交
进度的函数。** copy-run 的长度、LoopMax 16-token block 的链深，都是同一预算
问题的不同动作；固定 `chain_k`、固定 `LOOPMAX_BLOCKS` 必然在低负载或高负载
一端受损。

## 两条独立证据

### Copy-run：价格升高，最优长度下降

Huginn、H800 PCIe、512/128 输出、单组 prompt，AB 对照同卡 AR：

| Batch | 固定 6 | price 0.10 | 0.25 | 0.50 | 最优 |
|---:|---:|---:|---:|---:|---|
| 1 | **49.84** | 49.59 | 48.58 | 44.85 | 固定 6 |
| 8 | 181.80 | 185.01 | **185.63** | 178.86 | 0.25 |
| 32 | 386.52 | 414.10 | 430.84 | **444.39** | 0.50 |
| 64 | 458.12 | 501.18 | 537.54 | **587.86** | 0.50 |

价格升高会让复制变短、行数下降，但带来更多串行重启；B1 是延迟受限，
B64 是行成本受限，所以最优方向相反。

### LoopMax block：B1 要 2 block，B8 要 1 block

同一 H800、SGLang 0.5.23、FA3、512 token：

| Batch | 1 block | 2 blocks | 最优 |
|---:|---:|---:|---|
| 1 | 147.44 | **212.61** | 2 blocks |
| 8 | **752.70** | 627.66 | 1 block |

B1 单 block 慢 30.7%，B8 单 block 快 19.9%。把 active<=4 的 cap 写成
`min(depth, 2)`、否则 `min(depth, 1)` 后，B8 从 627.66 升到 **763.33
tok/s（+21.6%）**。这是同一“行价格”机制在另一个动作上的验证。

## 初版统一策略

`bench/recurrent/speculation_budget.py`：

```python
budget = LoadBudget()
budget.copy_price(active)   # 0.10 / 0.25 / 0.50
budget.block_depth(active)  # 2 for active<=4, else 1
budget.copy_length(width, active, max_length=8)
```

断点是测量得到的，不是通用常数；新模型/新卡必须重新校准。它的意义是给两类
投机动作一个共同接口，而不是继续分别调 `chain_k` 和 `LOOPMAX_BLOCKS`。

## 接入点

- Copy：`copyloop_adaptive_load` 已接受 `copy_price`；下一步由 batch controller
  在每轮开始时用 `budget.copy_price(active)` 设置。
- LoopMax：`loopmax/sglang/runtime/rounds.py` 的 `depths` 已支持 per-lane
  `room`；初版 patch 用 `budget.block_depth(n)` 作为 cap。
- 真正的 per-request 版本：把 `depths[lane]` 设为
  `1 + 1[该 lane 的边际接受收益 > 当前行价格]`，并把全局
  `2 * gated < n` 门控换成逐 lane 预算门控；需要把长链请求与单 block
  请求分组，避免固定 batch 图仍然为未选中 lane 付行成本。

## per-request `room` 的负结果与 cohort 规划器

只按上一轮接受率设置 `room`（≥0.80 给 2 block）时，B8 为 **766.80 tok/s**，
与全局 cap 的 763.33 只差 0.45%。packed graph 仍为整批 lane 计算扩展 stage，
`room` 只关闭 open mask，**不减少实际 row**。因此需要真正的 cohort 拆分。

新增 `bench/recurrent/cohort_budget.py`：

```python
plan = plan_cohorts(rates, extra_blocks, remaining=remaining)
# long: 获得第二个 block 的请求
# short: 保持单 block 的请求
```

每个额外 block 的行成本相同，所以按预测接受率降序取前 `extra_blocks` 个请求
就是该预算下的贪心最优；`remaining` 不足 2 个 block 的请求不会被选中。
B8 实测接受率 0.974/0.803/0.800/…/0.702，预算 2 时选前两个，而不是平均分配。

运行时接入需要把请求分成两组，各自跑 front + (extend) + finish，再按原
request 顺序合并；直接改 `room` 不行。`tests/test_cohort_budget.py` 已覆盖
预算、短剩余、单调性和实测 B8 数据。

## 测试

- `tests/test_speculation_budget.py`：价格分层、block 深度随并发收缩、
  同一价格下 copy 长度不增、非法断点拒绝。
- 现有 `tests/test_adaptive_copyloop.py`、`tests/test_draft_portfolio.py`
  覆盖 copy 选择器/运行时精确性。
- SGLang 证据见
  [20261210-loopmax-reproduction](../../experiments/20261210-loopmax-reproduction/README.md)。

## 尚未证明

- 端到端只测了 Huginn、固定 GSM8K prompt、512/128 输出；不是 7 benchmark
  全量平均。
- B8 LoopMax 是单次运行；B1/B8 的 AR server 与 LoopMax server 的 overlap
  配置不同，倍数对 LoopMax 偏保守。
- 还没有 per-request 分组调度；当前 cap 是 batch 级。
- copy 的 0.10 在 B4 仍比固定 6 慢约 2%，低负载最优动作还没被价格族完全覆盖。
