# WFD 真实生成 CUDA Graph A/B（A800，2026-11-25）

在原生真实 WFD 调度器上捕获核心 R 计算，保留真实 greedy 验证、拒绝和回滚；没有采用 exp5 的强制接受调度。仅支持 batch=1、Ouro、固定完整四循环、无 KV sharing/自适应退出。P、C 和调度控制仍为 eager。

两个模型 × 两个深度 × 两个数据集（各原始前 5 题），固定输出 128 token、FP16、每题 3 次重复。每个模型/深度配置独占一张 A800，三个执行路径共用同一个已加载模型，按固定随机置换和轮换顺序交替测量。

三条路径为原始 eager、graph adapter 的 eager 对照、CUDA Graph。后两者使用相同的静态 KV、Rope 表、逐行 varlen attention 和计算顺序，区别为直接执行或 graph replay；两者与原始 eager 的 KV/attention 组织并非完全相同。

共 360 条请求、46080 个输出 token；graph 与相同 adapter eager 的 120 对请求完整 token 和接受/回滚计数全部一致。graph 路径共实际拒绝 1080 次草稿，验证了回滚路径。每个数据集每引擎 15 条请求，† 表示至少一条未通过独立 HF 参考，不计完整结果组的严格速度排名。

| 模型 | 深度 | 数据集 | 原始 eager tok/s | adapter eager tok/s | graph tok/s | graph 相对同 adapter eager | graph 相对原始 eager |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| ouro-1.4b | 1 | gsm8k | 28.39 † | 30.55 | 98.36 | 3.22× | 3.46× |
| ouro-1.4b | 1 | math500 | 28.53 | 30.45 | 94.79 | 3.11× | 3.32× |
| ouro-1.4b | 2 | gsm8k | 19.47 | 21.81 | 73.59 | 3.37× | 3.78× |
| ouro-1.4b | 2 | math500 | 19.19 | 21.46 | 71.12 | 3.31× | 3.71× |
| ouro-2.6b | 1 | gsm8k | 15.19 | 16.19 | 54.77 | 3.38× | 3.61× |
| ouro-2.6b | 1 | math500 | 15.08 | 16.18 | 52.64 | 3.25× | 3.49× |
| ouro-2.6b | 2 | gsm8k | 9.96 | 11.26 | 38.85 | 3.45× | 3.90× |
| ouro-2.6b | 2 | math500 | 9.94 | 11.16 | 37.70 | 3.38× | 3.79× |

每题先取三次耗时中位数，再按总输出 token / 中位耗时总和计算吞吐。所有测量请求的额外捕获时间均为 0。首次预热预捕获 15 个四深度子集的图，捕获成本单独保存在 summary.json 的 warmups 中；这里展示预热后的完整 engine 请求时间，包含 prefill、调度和输出，不是纯 decode 吞吐。

静态 KV 跨请求复用，重写 prompt 前缀，长度参数屏蔽旧后缀；输出另行 clone，避免后续图重放覆盖仍在验证的草稿。当前图路径还使用了作者 graph adapter 的 KV 访问方式，故相对原始 eager 的变化包含这些工程调整；隔离 graph replay 收益应看“相对同 adapter eager”一列。与原始 eager 输出存在差异时，实际回滚工作量也可能变化。

独立参考检查数：`{"eager": 117, "graph_adapter_eager": 120, "cuda_graph": 120}`（各引擎 120 请求）。完整差异仍保留，不将 FP16 路径差异解释为任务准确率。该实验没有测新 graph AR 基线，所列倍率是执行引擎之间的 A/B 倍率。

代码入口为 bench/wfd_cuda_graph.py，标准 runner 配置为 configs/wfd_cuda_graph.json；原生调度器与上游 submodule 未改写。原始记录和图捕获成本在本目录各模型/深度的 requests.jsonl 与 status.json。历史四方法主比较保持原状，不以本次 batch=1 原型覆盖原报告。

## 代码与复现

- [图执行实现](../bench/wfd_cuda_graph.py)；[可选配置](../configs/wfd_cuda_graph.json)。默认主矩阵仍使用原 eager 路径。
- [完整统计与审计](benchmarks/wfd_cuda_graph_20261125/summary.json)。其中包含运行源码哈希、每个配置的冷启动与捕获耗时。
- 通过标准 runner 的 8-token AR/投机验证：GSM8K 与 MATH-500 各 5 题均通过同路径 AR 与独立参考检查。它不替代上表 128-token 真实生成 A/B，也不是完整 128-token AR 性能测量。

标准 runner 的可选图配置：

```bash
source scripts/project_env.sh
.venvs/tools/bin/python -m bench.run --config configs/wfd_cuda_graph.json \
  --model-root "$BENCH_MODEL_ROOT" --samples "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json" \
  --output results/wfd_cuda_graph_new --gpus 0,1,2,3 --execute
```

本次三引擎 A/B 的运行入口为 `scripts/run_wfd_graph_ab.sh <GPU> --model <ouro-1.4b|ouro-2.6b> --depth <1|2>`，每个配置仅运行一次，已有输出时拒绝覆盖。汇总命令为 `.venvs/tools/bin/python scripts/summarize_wfd_cuda_graph.py`。所有命令前均须加载 project_env.sh，GPU 应提前确认空闲。原始 A/B 文件位于本机 results/wfd_cuda_graph_ab_20261125，未纳入 Git。
