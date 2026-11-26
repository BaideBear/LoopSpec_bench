# NVIDIA A800 实验总结

主表统一展示不同模型、草稿深度、batch、数据集下四种方法的 **TTFT、TPOT 和吞吐量**，WFD 使用 **CUDA Graph**。GPU 为 NVIDIA A800-SXM4-80GB，各配置使用单张 GPU。

[四方法统一对比](#comparison) · [投机命中与失败统计](#speculation-counters) · [历史测量口径](#baseline-throughput) · [WFD Graph A/B](#wfd-cuda-graph) · [延迟审计与口径](#latency)

当前模型为 Ouro-1.4B/2.6B。Huginn 尚无完成验证的对比结果。表中的“不支持”和“未测”分别表示实现限制和缺少该项测量。

<!-- a800:comparison:start -->

<a id="comparison"></a>

## 四方法统一对比：TTFT、TPOT 与吞吐量

每行固定模型、草稿深度、batch 和数据集，四种方法分别列出 TTFT（ms）、TPOT（ms/token）和请求吞吐量（整个 batch 的总输出 token/s）。WFD 列全部采用核心 R 的 CUDA Graph 路径。

batch=1 的三项指标均来自同一轮 3 次重复的延迟实验，吞吐量也使用该轮完整请求耗时，不与早期吞吐或独立 Graph A/B 的耗时拼接。batch=2/4 仅 LoopCache 有历史吞吐（标 *，5 次重复），其 TTFT/TPOT 未测。WFD 图实现及 LoopSpec/CopyLoop 当前不支持 batch=2/4，三项均标“不支持”。

所有 prefill 均为 eager；FP16、greedy、目标四循环、固定输出 128 token；GSM8K/MATH-500 各原始前 5 题。每题先对重复取中位数，TTFT/TPOT 再对五题取均值；吞吐量以总输出 token 除以各题请求耗时中位数之和。WFD/LoopCache 测 engine 时间，LoopSpec/CopyLoop 测客户端时间。LoopCache 首 token 之后的请求内图捕获计入 TPOT。LoopSpec 使用原 x1-only 配置，双候选补测见命中统计。† 表示完整序列校验存在差异，该组不参与严格速度排名。

| 模型 | 深度 | batch | 数据集 | WFD CUDA Graph TTFT | WFD CUDA Graph TPOT | WFD CUDA Graph tok/s | LoopSpec TTFT | LoopSpec TPOT | LoopSpec tok/s | CopyLoop TTFT | CopyLoop TPOT | CopyLoop tok/s | LoopCache TTFT | LoopCache TPOT | LoopCache tok/s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ouro-1.4b | 1 | 1 | gsm8k | 78.46 | 9.614 | 98.50 | 69.50 | 4.564 | 197.22 | 82.32 | 4.158 | 209.80 | 91.15 | 8.095 | 114.26 |
| ouro-1.4b | 1 | 1 | math500 | 80.59 | 10.019 | 94.63 | 68.70 † | 4.649 † | 194.00 † | 81.78 † | 4.033 † | 215.27 † | 117.32 | 8.651 | 105.26 |
| ouro-1.4b | 1 | 2 | gsm8k | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 217.92 * |
| ouro-1.4b | 1 | 2 | math500 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 201.99 * |
| ouro-1.4b | 1 | 4 | gsm8k | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 411.88 * |
| ouro-1.4b | 1 | 4 | math500 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 378.20 * † |
| ouro-1.4b | 2 | 1 | gsm8k | 80.43 | 13.085 | 73.46 | 73.38 | 6.400 | 144.43 | 77.90 | 5.326 | 169.66 | 89.68 | 13.391 | 71.50 |
| ouro-1.4b | 2 | 1 | math500 | 81.93 | 13.582 | 70.86 | 72.24 † | 6.580 † | 140.98 † | 75.89 † | 5.181 † | 174.53 † | 110.39 † | 13.907 † | 68.17 † |
| ouro-1.4b | 2 | 2 | gsm8k | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 140.93 * |
| ouro-1.4b | 2 | 2 | math500 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 134.01 * |
| ouro-1.4b | 2 | 4 | gsm8k | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 267.26 * |
| ouro-1.4b | 2 | 4 | math500 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 255.06 * † |
| ouro-2.6b | 1 | 1 | gsm8k | 152.61 | 17.129 | 54.98 | 144.98 | 7.772 | 113.05 | 132.40 | 6.278 | 137.56 | 174.26 | 14.616 | 63.04 |
| ouro-2.6b | 1 | 1 | math500 | 152.54 | 17.871 | 52.84 | 142.68 † | 7.956 † | 111.03 † | 133.95 | 5.916 | 144.32 | 212.77 | 15.275 | 59.45 |
| ouro-2.6b | 1 | 2 | gsm8k | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 119.43 * |
| ouro-2.6b | 1 | 2 | math500 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 112.96 * |
| ouro-2.6b | 1 | 4 | gsm8k | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 225.78 * |
| ouro-2.6b | 1 | 4 | math500 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 211.65 * † |
| ouro-2.6b | 2 | 1 | gsm8k | 157.70 | 24.996 | 38.42 | 127.72 | 11.928 | 77.89 | 136.93 | 8.846 | 101.60 | 178.83 | 25.422 | 37.58 |
| ouro-2.6b | 2 | 1 | math500 | 158.99 | 25.795 | 37.24 | 124.31 | 12.165 | 76.69 | 139.85 † | 8.026 † | 110.44 † | 223.14 † | 26.338 † | 35.86 † |
| ouro-2.6b | 2 | 2 | gsm8k | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 74.10 * |
| ouro-2.6b | 2 | 2 | math500 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 71.13 * |
| ouro-2.6b | 2 | 4 | gsm8k | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 140.64 * |
| ouro-2.6b | 2 | 4 | math500 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 未测 | 未测 | 133.88 * † |

[本表完整 CSV](benchmarks/a800_20261125/unified_comparison.csv)；[batch=1 测量与校验](benchmarks/latency_ouro_20261125/summary.json)、[延迟审计](benchmarks/latency_ouro_20261125/audit.json)、[历史 batch=2/4 吞吐来源](benchmarks/a800_20261125/comparison.csv)。复现汇总：加载 `scripts/project_env.sh` 后运行 `.venvs/tools/bin/python scripts/publish_a800_comparison.py`。

<!-- a800:comparison:end -->

<details>
<summary>展开历史 eager 吞吐、实验设置与 T4 对照</summary>

<!-- a800:baseline:start -->

<a id="baseline-throughput"></a>

## 历史四方法吞吐（2026-11-25）

本节是启用 WFD CUDA Graph 之前的历史吞吐矩阵：WFD 的 R 为 eager，表内 torch 指 attention 后端。LoopCache 的 flash 指 prefill attention，decode 使用原生索引 Triton 路径。后续图模式结果见 [WFD A/B](#wfd-cuda-graph)，不替换本节的历史耗时。

实验日期：2026-11-25。GPU 为 NVIDIA A800-SXM4-80GB，各配置使用单张 GPU，无多卡切分。本报告从本机已完成的 `results/a800_20261125/comparison_native/` 导出；小体积统计表、审计摘要和图表随 Git 保存，逐请求原始记录继续保留在本机。

### 主要结论

- 48 个计划配置全部结束：32 个支持配置执行完成，16 个受 LoopSpec/CopyLoop 原生 batch 限制，明确标记不支持。
- 2600 条测量记录、640000 个输出 token 和 20 条独立参考请求已核查；模型及数据文件哈希、四套环境依赖检查通过。审计通过表示记录完整，不表示所有输出序列相同。
- 64 个已测配置/数据集结果中，44 个通过严格序列校验，20 个存在差异并排除出有效排名。GSM8K 为 29 个通过、3 个差异；MATH-500 为 15 个通过、17 个差异。
- GSM8K 中，LoopCache depth=1 的合格请求吞吐随 batch 1→2→4 增加：1.4B 为 114.11→217.92→411.88 token/s，2.6B 为 62.62→119.43→225.78 token/s。
- 在相同客户端计时层级、且两者均通过校验的 4 个模型/数据集/深度组合中，CopyLoop 请求吞吐均高于 LoopSpec。不能把该观察解释为跨框架纯算法收益。

### 实验设置

| 项目 | 设置 |
| --- | --- |
| 模型 | Ouro-1.4B、Ouro-2.6B；目标完整循环次数 4 |
| 数据 | GSM8K test、MATH-500 test，固定版本发布顺序索引 0–4，各 5 题 |
| 参数 | greedy、FP16、草稿深度 1/2、batch 1/2/4 |
| 输出与重复 | 每份固定 128 token，忽略 EOS；预热 1 次、测量 5 次 |
| batch | 同一题目的多个独立副本，使用原生 batch，不代表混合题目负载 |
| 后端 | WFD torch；LoopCache flash/method 1；LoopSpec/CopyLoop triton |
| KV 池 | 服务端 AR 与投机均为 8192 个物理槽位，逻辑上下文 2048 |
| 统计 | 每题取 5 次耗时中位数，再以总输出 token / 耗时总和计算吞吐 |
| 区间 | 按原始题目 ID 配对 bootstrap 1000 次，重复与 batch 副本不是独立样本 |

WFD/LoopCache 测进程内 engine 请求时间，LoopSpec/CopyLoop 测客户端完整 HTTP 请求时间。原生框架、kernel、CUDA graph 和接口开销均可能影响结果，两个计时层级分别解释。启动、JIT 和预热在测量外；顺序为先 AR 后投机，没有随机交替。独立 HF 四循环 greedy 参考只用于序列核验，不作性能分母。

### 四方法请求吞吐

单位为整个 batch 的总输出 token/s；括号内为同框架 AR 耗时中位数总和 / 投机耗时中位数总和。† 表示严格序列不一致，保留耗时但不计合格排名。LoopCache 没有合格同路径 AR，倍率留空。

#### gsm8k

| 模型 | 深度 | batch | WFD（engine） | LoopSpec（client） | CopyLoop（client） | LoopCache（engine） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ouro-1.4b | 1 | 1 | 26.93 (2.13×) † | 197.28 (2.39×) | 214.89 (2.62×) | 114.11 |
| ouro-1.4b | 1 | 2 | 50.97 (2.83×) | 不支持 | 不支持 | 217.92 |
| ouro-1.4b | 1 | 4 | 102.67 (2.82×) † | 不支持 | 不支持 | 411.88 |
| ouro-1.4b | 2 | 1 | 19.97 (1.54×) | 145.67 (1.77×) | 169.93 (2.07×) | 71.41 |
| ouro-1.4b | 2 | 2 | 31.38 (1.84×) | 不支持 | 不支持 | 140.93 |
| ouro-1.4b | 2 | 4 | 66.98 (1.86×) † | 不支持 | 不支持 | 267.26 |
| ouro-2.6b | 1 | 1 | 15.88 (2.29×) | 116.34 (2.73×) | 136.51 (3.22×) | 62.62 |
| ouro-2.6b | 1 | 2 | 27.54 (3.18×) | 不支持 | 不支持 | 119.43 |
| ouro-2.6b | 1 | 4 | 55.11 (3.21×) | 不支持 | 不支持 | 225.78 |
| ouro-2.6b | 2 | 1 | 10.19 (1.48×) | 78.57 (1.85×) | 102.04 (2.40×) | 37.59 |
| ouro-2.6b | 2 | 2 | 16.50 (1.80×) | 不支持 | 不支持 | 74.10 |
| ouro-2.6b | 2 | 4 | 35.23 (2.03×) | 不支持 | 不支持 | 140.64 |

#### math500

| 模型 | 深度 | batch | WFD（engine） | LoopSpec（client） | CopyLoop（client） | LoopCache（engine） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ouro-1.4b | 1 | 1 | 27.13 (2.15×) | 194.20 (2.38×) † | 220.02 (2.71×) † | 105.41 |
| ouro-1.4b | 1 | 2 | 50.78 (2.82×) † | 不支持 | 不支持 | 201.99 |
| ouro-1.4b | 1 | 4 | 101.24 (2.79×) † | 不支持 | 不支持 | 378.20 † |
| ouro-1.4b | 2 | 1 | 19.31 (1.51×) | 141.89 (1.75×) † | 174.04 (2.14×) † | 68.17 † |
| ouro-1.4b | 2 | 2 | 30.90 (1.81×) | 不支持 | 不支持 | 134.01 |
| ouro-1.4b | 2 | 4 | 65.68 (1.82×) † | 不支持 | 不支持 | 255.06 † |
| ouro-2.6b | 1 | 1 | 15.91 (2.30×) | 113.96 (2.70×) † | 143.97 (3.43×) | 58.95 |
| ouro-2.6b | 1 | 2 | 27.17 (3.14×) | 不支持 | 不支持 | 112.96 |
| ouro-2.6b | 1 | 4 | 54.27 (3.19×) | 不支持 | 不支持 | 211.65 † |
| ouro-2.6b | 2 | 1 | 10.19 (1.48×) | 77.11 (1.83×) | 111.39 (2.64×) † | 35.94 † |
| ouro-2.6b | 2 | 2 | 16.29 (1.78×) † | 不支持 | 不支持 | 71.13 |
| ouro-2.6b | 2 | 4 | 34.78 (2.00×) † | 不支持 | 不支持 | 133.88 † |

### 一致性与使用范围

| 方法 | 完成配置 | 不支持配置 | 通过的数据集结果 | 序列差异结果 |
| --- | ---: | ---: | ---: | ---: |
| wfd | 12 | 0 | 16 | 8 |
| loopspec | 4 | 8 | 5 | 3 |
| copyloop | 4 | 8 | 5 | 3 |
| loopcache | 12 | 0 | 18 | 6 |

一个配置覆盖两个数据集。严格校验检查全部重复及 batch 内每份输出，与同方法 AR（若有）和独立参考比较。序列差异不等于数学答案错误，本实验未测全数据集准确率。已定位的 FP16 logits 近似平局案例来自额外的 WFD SDPA 对照，不能据此归因主比较的全部差异。

### 与 T4 结果的关系

[T4 报告](t4_benchmark_summary.md) 与本轮具有相同的模型规模、数据集、固定题目索引、输出预算、深度与 batch 轴；但运行配置不同：

| 项目 | T4 历史测量 | A800 主比较 |
| --- | --- | --- |
| WFD attention | sdpa 参考路径 | 作者默认 torch 融合路径 |
| LoopCache attention | math | flash |
| 服务物理 KV（AR/投机） | 2048 / 4096 | 8192 / 8192 |
| 服务端请求计时 | HTTP 区间，排除日志解析 | 外层完整请求区间；本轮未提取 decode 日志 |
| 数据集结果通过/差异 | 44 / 20；差异均在 MATH-500 | 44 / 20；GSM8K 也有 3 项差异 |

因此，本报告不提供“纯 A800/T4 硬件加速倍数”。即使总通过数相同，通过的具体配置也不同。T4 旧依赖快照位于 `configs/environments/t4/`，A800 快照位于 `configs/environments/`。T4 的旧请求记录没有 A800 新增的内嵌模型 manifest 字段；当前汇总不会把缺少该字段的记录与已验证模型身份的参考混用。

### 审计、图表与复现

- [逐配置 CSV（含 95% 区间）](benchmarks/a800_20261125/comparison.csv)
- [审计摘要](benchmarks/a800_20261125/audit.json) 与 [配置/来源及发布文件哈希](benchmarks/a800_20261125/provenance.json)
- [吞吐 PNG](benchmarks/a800_20261125/throughput.png) / [PDF](benchmarks/a800_20261125/throughput.pdf)
- [同框架 AR 加速比 PNG](benchmarks/a800_20261125/own_ar_speedup.png) / [PDF](benchmarks/a800_20261125/own_ar_speedup.pdf)

上游四个提交均与 T4 报告固定版本相同；模型/数据来源 revision 与模型 manifest 哈希见上述来源记录和审计。运行步骤见 [运行说明](running.md)。原始 JSONL、参考 token、详细差异和完整环境快照留在本机 `results/a800_20261125/`，不随本摘要提交。仅凭已发布摘要不能重新执行逐请求核验。主结果只读取 full_wfd_torch 的 WFD、full 的 LoopCache、full_servers_8192 的服务方法，不混入 SDPA 对照或早期失败运行。

本文数值对应合并 T4 的恢复/报表改进之前已完成的 A800 实验。本次合并没有重跑或改写历史请求耗时；合并后的代码已在单独输出目录重建全部 96 行汇总，并核对状态、排名资格与吞吐/AR 倍率逐项保持一致。每个数据集仅 5 个固定样本，bootstrap 区间不能支持完整数据集或其他 GPU 上的一般性排名。

<!-- a800:baseline:end -->

</details>

<details>
<summary>展开 WFD CUDA Graph 三路径 A/B 与复现</summary>

<!-- a800:graph:start -->

<a id="wfd-cuda-graph"></a>

## WFD 真实生成 CUDA Graph A/B（2026-11-25）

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

代码入口为 bench/wfd_cuda_graph.py，标准 runner 配置为 configs/wfd_cuda_graph.json；原生调度器与上游 submodule 未改写。原始记录和图捕获成本在本机 results/wfd_cuda_graph_ab_20261125/ 各模型/深度的 requests.jsonl 与 status.json。历史四方法主比较保持原状，不以本次 batch=1 原型覆盖原报告。

### 代码与复现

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

<!-- a800:graph:end -->

</details>

<details>
<summary>展开 TTFT/TPOT 详细口径与原始延迟表</summary>

<!-- a800:latency:start -->

<a id="latency"></a>

## Ouro TTFT / TPOT（2026-11-25）

两个模型、两种草稿深度的 batch=1 矩阵已结束。

FP16、greedy、每份输出 128 token；GSM8K/MATH-500 各固定原始前 5 题，每题重复 3 次，预热 1 次。所有 prefill 保持 eager；WFD 核心 R 使用新增的真实 CUDA Graph 路径，其他方法保留原生解码实现。

TTFT 从请求开始到首个已提交 token 可用；TPOT=(完整请求时间−TTFT)/127，排除首 token 之前的时间。每题先取三次测量中位数，再对五题取均值。服务方法按客户端 SSE 接收首 token 计时，进程内方法按 engine 首 token 可用计时，计时层级分开解读。

本轮测量投机生成路径，未补测 AR；一致性检查依据独立 HF 参考，不使用历史 AR 时间作为当前延迟分母。

LoopCache 在首 token 之后的请求内 graph 捕获成本计入 TPOT；它不同于旧报告排除捕获时间的 native decode TPOT。未记录首 token 边界的旧数据不补造 TTFT。† 表示完整序列与独立参考或同路径 AR 存在差异，不参与严格速度排名。

| 模型 | 深度 | 数据集 | 方法 | TTFT（ms） | TPOT（ms/token） | 计时层级 | 校验 |
| --- | ---: | --- | --- | ---: | ---: | --- | --- |
| ouro-1.4b | 1 | gsm8k | copyloop | 82.32 | 4.158 | client_streaming | 通过 |
| ouro-1.4b | 1 | gsm8k | loopcache | 91.15 | 8.095 | engine_first_token | 通过 |
| ouro-1.4b | 1 | gsm8k | loopspec | 69.50 | 4.564 | client_streaming | 通过 |
| ouro-1.4b | 1 | gsm8k | wfd | 78.46 | 9.614 | engine_first_token | 通过 |
| ouro-1.4b | 1 | math500 | copyloop | 81.78 | 4.033 | client_streaming | † |
| ouro-1.4b | 1 | math500 | loopcache | 117.32 | 8.651 | engine_first_token | 通过 |
| ouro-1.4b | 1 | math500 | loopspec | 68.70 | 4.649 | client_streaming | † |
| ouro-1.4b | 1 | math500 | wfd | 80.59 | 10.019 | engine_first_token | 通过 |
| ouro-1.4b | 2 | gsm8k | copyloop | 77.90 | 5.326 | client_streaming | 通过 |
| ouro-1.4b | 2 | gsm8k | loopcache | 89.68 | 13.391 | engine_first_token | 通过 |
| ouro-1.4b | 2 | gsm8k | loopspec | 73.38 | 6.400 | client_streaming | 通过 |
| ouro-1.4b | 2 | gsm8k | wfd | 80.43 | 13.085 | engine_first_token | 通过 |
| ouro-1.4b | 2 | math500 | copyloop | 75.89 | 5.181 | client_streaming | † |
| ouro-1.4b | 2 | math500 | loopcache | 110.39 | 13.907 | engine_first_token | † |
| ouro-1.4b | 2 | math500 | loopspec | 72.24 | 6.580 | client_streaming | † |
| ouro-1.4b | 2 | math500 | wfd | 81.93 | 13.582 | engine_first_token | 通过 |
| ouro-2.6b | 1 | gsm8k | copyloop | 132.40 | 6.278 | client_streaming | 通过 |
| ouro-2.6b | 1 | gsm8k | loopcache | 174.26 | 14.616 | engine_first_token | 通过 |
| ouro-2.6b | 1 | gsm8k | loopspec | 144.98 | 7.772 | client_streaming | 通过 |
| ouro-2.6b | 1 | gsm8k | wfd | 152.61 | 17.129 | engine_first_token | 通过 |
| ouro-2.6b | 1 | math500 | copyloop | 133.95 | 5.916 | client_streaming | 通过 |
| ouro-2.6b | 1 | math500 | loopcache | 212.77 | 15.275 | engine_first_token | 通过 |
| ouro-2.6b | 1 | math500 | loopspec | 142.68 | 7.956 | client_streaming | † |
| ouro-2.6b | 1 | math500 | wfd | 152.54 | 17.871 | engine_first_token | 通过 |
| ouro-2.6b | 2 | gsm8k | copyloop | 136.93 | 8.846 | client_streaming | 通过 |
| ouro-2.6b | 2 | gsm8k | loopcache | 178.83 | 25.422 | engine_first_token | 通过 |
| ouro-2.6b | 2 | gsm8k | loopspec | 127.72 | 11.928 | client_streaming | 通过 |
| ouro-2.6b | 2 | gsm8k | wfd | 157.70 | 24.996 | engine_first_token | 通过 |
| ouro-2.6b | 2 | math500 | copyloop | 139.85 | 8.026 | client_streaming | † |
| ouro-2.6b | 2 | math500 | loopcache | 223.14 | 26.338 | engine_first_token | † |
| ouro-2.6b | 2 | math500 | loopspec | 124.31 | 12.165 | client_streaming | 通过 |
| ouro-2.6b | 2 | math500 | wfd | 158.99 | 25.795 | engine_first_token | 通过 |

[完整 CSV](benchmarks/latency_ouro_20261125/summary.csv)、[汇总/校验信息](benchmarks/latency_ouro_20261125/summary.json) 和 [完整性审计](benchmarks/latency_ouro_20261125/audit.json)。原始记录位于本机 results/latency_ouro_pilot/main，未纳入 Git。Huginn 面板将在权重和一致性验证完成后单独补充。

<!-- a800:latency:end -->

</details>

<!-- a800:counters:start -->

<a id="speculation-counters"></a>

## 投机命中与验证失败统计（2026-11-26）

Ouro-1.4B/2.6B；GSM8K/MATH-500 各原始前 5 题；greedy、FP16、batch=1、固定 128 输出 token、每题 3 次重复。以下概率都是本组实测事件频率，按计数求和后相除；重复请求和同一序列内的事件不是独立样本，不能据此推断总体置信区间。

原报告的 LoopSpec depth=1/2 是两个独立的 x1 深度配置，没有开启 x2。本次另测 `--first 1 --second 2`，用于回答真正双候选模式的统计。双候选共 60 请求，其他每类 120 请求；Wavefront 使用最近报告的真实 CUDA Graph 路径。包含序列参考不一致的配置用于诊断，命中失败不等于输出错误或数学答题错误。

### 1. LoopSpec：x1=深度 1，x2=深度 2 的补测

| 指标 | 次数 / 分母与比例 |
| --- | --- |
| x1 命中失败 | 729/7620 = 9.57% |
| x1 失败后，被 x2 命中 | 441/729 = 60.49% |
| x2 预测失败（不论 x1 是否命中，全部最终验证） | 369/7620 = 4.84% |
| x2 验证失败（已进入 x2 验证为条件） | 72/513 = 14.04% |
| x2 验证失败占全部最终验证 | 72/7620 = 0.94% |
| x2 分支实际启动 / x2 读出机会 | 732/9231 = 7.93% |
| 执行 x2 读出的 lane / 执行 x1 读出的 lane | 9231/10248 = 90.08% |
| x2 产生不同于 x1 的候选 / x2 读出机会 | 888/9231 = 9.62% |
| 最终进入 x2 验证 / 全部最终验证 | 513/7620 = 6.73% |
| x1 失败时没有可验证 x2 | 216/729 = 29.63% |

x2 的“读出”是执行第二深度的候选预测；“实际启动”是该候选对应的子分支确实进入下一轮 pre/GPU 计算。不同候选可能因预算结束或其他分支验证失败而在执行前被剪掉，所以候选产生数与实际启动数分别计数。若以 x1 分支实际启动数为分母，x2/x1 启动工作量比为 732/9168 = 7.98%。最终启用 x2 验证不同于提前启动 x2，不能用 second_verifications 冒充启动数。

x2 总体预测失败率直接把每个 lane 的二级读出与该 lane 最终完整深度预测比较，包含 x1 已命中的情况，也包含 x2 与 x1 相同而未生成独立分支的情况。条件验证失败率仅统计 x1 失败且存在不同 x2 候选的子集。

| 模型 | 数据集 | x1 失败 | x1 失败后 x2 命中 | x2 总体预测失败 | x2 条件验证失败 | x2 分支启动 / 二级读出 |
| --- | --- | --- | --- | --- | --- | --- |
| ouro-1.4b | gsm8k | 219/1905 = 11.50% | 147/219 = 67.12% | 102/1905 = 5.35% | 21/168 = 12.50% | 240/2394 = 10.03% |
| ouro-1.4b | math500 | 222/1905 = 11.65% | 114/222 = 51.35% | 141/1905 = 7.40% | 33/147 = 22.45% | 234/2415 = 9.69% |
| ouro-2.6b | gsm8k | 141/1905 = 7.40% | 99/141 = 70.21% | 51/1905 = 2.68% | 3/102 = 2.94% | 129/2199 = 5.87% |
| ouro-2.6b | math500 | 147/1905 = 7.72% | 81/147 = 55.10% | 75/1905 = 3.94% | 15/96 = 15.62% | 129/2223 = 5.80% |

原 x1-only 矩阵（包含 x1 深度 1/2）的失败为 1089/15240 = 7.15%。x2 未开启，启动数为 0；x2 验证失败率的分母为 0，不能写成实测 0% 失败。此矩阵与补测深度构成不同，不直接比较混合总比例。

### 2. Wavefront：真实草稿接受与回滚

失败次数/验证次数：**1080/15240 = 7.09%**；回滚 1080 次。分母仅包括真实草稿比较，不包括 prefill 首 token。

| 模型 | 深度 | 数据集 | 验证失败 |
| --- | ---: | --- | --- |
| ouro-1.4b | 1 | gsm8k | 219/1905 = 11.50% |
| ouro-1.4b | 1 | math500 | 222/1905 = 11.65% |
| ouro-1.4b | 2 | gsm8k | 102/1905 = 5.35% |
| ouro-1.4b | 2 | math500 | 138/1905 = 7.24% |
| ouro-2.6b | 1 | gsm8k | 138/1905 = 7.24% |
| ouro-2.6b | 1 | math500 | 144/1905 = 7.56% |
| ouro-2.6b | 2 | gsm8k | 48/1905 = 2.52% |
| ouro-2.6b | 2 | math500 | 69/1905 = 3.62% |

### 3. CopyLoop：命中 block 长度与验证失败

原生 block 命中直方图的匹配前缀 m 共 5019 个 token、10260 次验证，**每次验证平均命中 0.4892 个拷贝 token**（含 m=0）。只在 m>0 的 2055 次中计算，平均为 2.4423。只在实际存在拷贝比较的 2112 个 block 中计算（含比较失败），平均为 2.3764。包括完整深度给出的 gold/修正 token 后，每次验证实际提交 15240/10260 = 1.4854 个 token；这不是纯拷贝命中长度。

| 失败口径 | 次数 / 分母与比例 |
| --- | --- |
| 验证后不能续用投机分支，需重启 | 1089/10140 = 10.74% |
| 拷贝 block 内 token 比较失败 | 99/5118 = 1.93% |
| 有拷贝比较的 block 中出现失败 | 99/2112 = 4.69% |
| 附：原生 first_reject / 所有 final lane | 1017/15552 = 6.54% |

重启率的分母为 chain_continues+chain_restarts，排除每个请求最后一次无需续用分支的验证。拷贝比较失败则只统计沿实际提交路径发生的拷贝 token 比较；每个 block 遇到首个失败便停止。所有 final lane 计数还包含已执行但最后没有提交的并行结果，以及没有保存独立 x1 候选的拷贝 lane；其原生 first_reject 比例不是严格的候选匹配失败率，不能与前三种口径混用。命中长度为 0 既可能没有拷贝比较，也可能第一次比较失败，不能把 m=0 的比例当作验证失败率。

本轮 8148/10260 = 79.42% 的验证事件没有拷贝 token 比较，因此包含全部事件的平均 m 较低。

| 模型 | 深度 | 数据集 | 平均命中拷贝长度 m | 平均实际提交 | 验证后重启 | 拷贝 token 比较失败 |
| --- | ---: | --- | ---: | ---: | --- | --- |
| ouro-1.4b | 1 | gsm8k | 0.3326 | 1.3285 | 219/1419 = 15.43% | 24/501 = 4.79% |
| ouro-1.4b | 1 | math500 | 0.4769 | 1.4699 | 222/1281 = 17.33% | 21/639 = 3.29% |
| ouro-1.4b | 2 | gsm8k | 0.3411 | 1.3368 | 99/1410 = 7.02% | 9/495 = 1.82% |
| ouro-1.4b | 2 | math500 | 0.4633 | 1.4564 | 138/1293 = 10.67% | 9/615 = 1.46% |
| ouro-2.6b | 1 | gsm8k | 0.4699 | 1.4699 | 141/1281 = 11.01% | 12/621 = 1.93% |
| ouro-2.6b | 1 | math500 | 0.7124 | 1.7070 | 147/1101 = 13.35% | 18/813 = 2.21% |
| ouro-2.6b | 2 | gsm8k | 0.4836 | 1.4836 | 48/1269 = 3.78% | 3/624 = 0.48% |
| ouro-2.6b | 2 | math500 | 0.7330 | 1.7302 | 75/1086 = 6.91% | 3/810 = 0.37% |

#### CopyLoop 命中长度分布

| 命中拷贝 token 数 m | 验证次数 |
| ---: | ---: |
| 0 | 8205 |
| 1 | 966 |
| 2 | 372 |
| 3 | 201 |
| 4 | 141 |
| 5 | 108 |
| 6 | 267 |

### 记录与审计

新增计数只在项目 local/ 中的原生后端副本增加 CPU 整数计数，上游 submodule、GPU 数学计算和接受/分支选择未改写。CopyLoop 新运行的 120 个完整输出和既有计数均与原延迟运行逐项一致。模型 manifest、输入哈希、样本/重复覆盖、计数守恒以及匹配前缀直方图与比较次数均已校验。诊断运行耗时不替换原性能表。

[完整计数 CSV](benchmarks/speculation_20261126/counters.csv)、[汇总与审计/来源哈希](benchmarks/speculation_20261126/summary.json)。原始请求和后端副本位于本机 results/speculation_audit_20261126/ 与 local/speculation_audit_backends/；LoopSpec 最终补测使用 loopspec_dual_extended 与 local/speculation_audit_backends_v2/loopspec，初轮 loopspec_dual 的 60 个请求另行保留、不混入。Wavefront 与原 x1-only 记录复用 results/latency_ouro_pilot/main。Huginn 未纳入此次统计。

<!-- a800:counters:end -->
