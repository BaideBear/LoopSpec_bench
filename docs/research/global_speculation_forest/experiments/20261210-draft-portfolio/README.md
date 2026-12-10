# Draft Action Portfolio V0：可变长度 copy-run 已打通

日期：2026-12-10。范围：先只实现“可变长度 copy-run”，不改分支、不改跨请求分配。
目标是把动作选择器、CopyLoop 钩子、CPU 差分测试和 CLI 研究臂接通，为后续
“copy-run / shallow-step / margin-branch 共用行预算”打底。

## 规则

复制长度不再固定为 6，而是由后缀匹配宽度和行价格决定：

```
L* = argmax_{0<=L<=8} [ sum_{i=1..L} P(accept >= i | width) - price * L ]
```

`price` 是一行额外投机工作的归一化成本（token 单位）。价格越高，复制越短；
没有匹配时返回 0，只保留当前提议 token。

先验 `P(accept >= L | width)` 来自 1,536 个 Huginn 贪心位置（2026-12-10 轨迹）：

| 后缀宽度 | L=1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | .252 | .142 | .089 | .058 | .043 | .038 | .031 | .031 |
| 2 | .544 | .379 | .242 | .148 | .121 | .104 | .104 | .088 |
| 3 | .688 | .422 | .257 | .211 | .183 | .183 | .156 | .147 |
| 4 | .840 | .713 | .648 | .592 | .542 | .494 | .456 | .419 |

在 `price=0.25` 时，宽度 4/3/2/1 分别选择 8/3/2/1 个复制 token；在 `price=0.5`
时选择 5/1/1/0。这给出了第一批可测的负载自适应点。

## 实现

- `bench/recurrent/draft_portfolio.py`：先验表、`copy_length()`、`expected_copy_tokens()`。
- `bench/recurrent/copyloop.py`：增加 `match_width()` 和可选 `length_fn`；`length_fn=None`
  时固定长度基线完全不变；新增 `AdaptiveCopyLoop`。
- `bench/recurrent/benchmark.py`：新增研究臂 `copyloop_adaptive`（默认 `price=0.25`）。
- 选择器是纯函数，不依赖 GPU、模型或运行时。

## 已验证

```sh
PYTHONPATH=.:tests /opt/anaconda3/bin/python3 -m unittest \
  tests.test_draft_portfolio tests.test_adaptive_copyloop \
  tests.test_sparse_chain tests.test_credit_chain -v
```

22 个测试通过。覆盖：

- 先验表单调、长度随价格单调不增；
- 宽度 4 在低价时产生 9 行链（1 + 8 复制），高价时缩短；
- `length_fn=0` 时退化为单 token 链；
- 高行价格在实际 Runtime 中减少循环行数，且输出不变；
- 混合 batch 的最终输出与全深度 `GreedyPipeline` 逐 token 一致；
- 现有 sparse/credit 链的因果与回滚测试未回归。

本机缺少 pinned CopyLoop 子模块，原有 CopyLoop 差分测试被跳过；已在 n33 的
Python 3.11 环境补跑 14 个测试：13 个通过，1 个需要真实 CUDA overflow 的测试跳过。
测试后远端 `copyloop.py` 已恢复，未留下临时文件。

## 下一轮测试

### T1：远端 CPU 差分

在 n33 上跑上述测试，再加 `tests.test_recurrent_copyloop`，确认固定长度基线未被钩子改变。

### T2：B1 运行时冒烟

同一张 H800、同一冻结 B1 组、128 输出：

- `copyloop`（固定 6）
- `copyloop_adaptive`（price 0.1 / 0.25 / 0.5）

每组每臂一次；先只验证逐 token 匹配、行数、复制长度分布和端到端时间，不做 64 批。
通过条件：输出匹配；自适应价格确实改变平均复制长度；至少一个价格不慢于固定 6。

### T3：B8/B64 行成本

记录每臂的实际行数、串行 core 调用、回滚行和吞吐。若高价（短复制）只在 B64 有利、
低价（长复制）只在 B1 有利，说明 `price` 可以作为负载信号，进入跨请求分配器。

### T4：加入 margin-branch

在 copy-run 命中率低的任务上，比较：

- 只用自适应 copy；
- 只用 shallow + 10% 门控 top-2；
- 两者按边际价值竞争同一行预算。

只有 T3 证明 `price` 能预测最优长度，T4 才值得实现。否则保留“可变 copy”作为独立
贡献，不把未验证的分支组合写成算法。

## 边界

- 先验来自 HF 单 token 贪心轨迹，不是 SGLang 流水线；价格与行成本尚未在线校准。
- 没有在线更新复制存活率；V0 是静态先验 + 可调价格。
- `AdaptiveCopyLoop` 的 `chain_k=8` 使单请求最大行数变为 9；运行时 arena 必须显式
  预留足够行，不能用默认 `max_rows=batch`。
- 没有采样验证；当前只覆盖 greedy。
- 这不是 SOTA 结果，只是把第一个动作接通并给出可证伪的测试。
