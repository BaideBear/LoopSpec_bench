# NVIDIA A800 实验总结

主表按模型、batch 和草稿采样时机拆分，每张表展示四种方法在三个数据集上的 **TTFT、TPOT、吞吐量和 AR 加速比**。WFD 的延迟与吞吐量使用 **CUDA Graph**；倍率是否来自历史测量在单元格中标明。GPU 为 NVIDIA A800-SXM4-80GB，各配置使用单张 GPU。

[四方法统一对比](#comparison) · [投机命中与失败统计](#speculation-counters-all) · [历史测量口径](#baseline-throughput) · [WFD Graph A/B](#wfd-cuda-graph) · [延迟审计与口径](#latency)

当前覆盖 Ouro-1.4B/2.6B 与 Huginn-3.5B，数据集为 GSM8K、MATH-500 和 HumanEval。Huginn 采用 BF16/32 循环，Ouro 采用 FP16/4 循环；Huginn 36/36 个结果组有严格序列差异（†），暂不参与有效速度排名。受支持配置的三项指标已全部补齐；“不支持”表示当前实现限制。

<!-- a800:comparison:start -->

<a id="comparison"></a>

## 四方法统一对比：TTFT、TPOT 与吞吐量

每张表固定模型、batch 和草稿采样时机，四种方法各占一行，横向对比 GSM8K、MATH-500、HumanEval 三个数据集的 TTFT（ms）、TPOT（ms/token）、请求吞吐量（整个 batch 的总输出 token/s）和同框架 AR 加速比。WFD 的 TTFT、TPOT、吞吐量全部采用核心 R 的 CUDA Graph 路径。

各组已测的三项指标均来自对应一轮 3 次重复的延迟实验，吞吐量也使用该轮完整请求耗时，不与早期吞吐或独立 Graph A/B 的耗时拼接。标 * 的 LoopCache batch=2/4 为历史吞吐（5 次重复），对应 TTFT/TPOT 未测；其余已补测 batch 使用同轮三项指标。WFD 图实现及 LoopSpec/CopyLoop 当前不支持 batch=2/4，三项均标“不支持”。

所有 prefill 均为 eager；greedy、固定输出 128 token；每个数据集各原始前 5 题。Ouro 使用 FP16、目标四循环、分别在第1次或第2次循环后采样草稿；Huginn 使用 BF16、目标 32 循环、分别在第8次或第16次循环后采样草稿。每题先对重复取中位数，TTFT/TPOT 再对五题取均值；吞吐量以总输出 token 除以各题请求耗时中位数之和。WFD/LoopCache 测 engine 时间，LoopSpec/CopyLoop 测客户端时间。LoopCache 首 token 之后的请求内图捕获计入 TPOT。LoopSpec 使用 x1-only 配置；CopyLoop 的 k=6。Huginn 各框架共用固定 seed、按绝对位置索引的 FP32 截断正态状态库，再转换为 BF16，防止调度顺序影响随机初始化。HumanEval 使用固定版本的函数补全提示词，仅测性能及参考序列一致性，未执行单元测试、未测 pass@1。† 表示完整序列校验存在差异，该组不参与严格速度排名。

AR 加速比定义为同方法配对 AR 与投机请求耗时中位数总和之比，包含 prefill。当前延迟轮未测配对 AR；表内“历史”倍率直接保留自 2026-11-25 的配对测量，不使用旧 AR 耗时重算当前倍率。WFD 的历史倍率额外标注 eager，不能当作当前 CUDA Graph 加速比。未有配对 AR 的配置标“未测”，LoopCache 原公开 batch API 没有合格同路径 AR。历史倍率的 † 按历史校验结果标注。

### ouro-1.4b · batch=1 · 第1次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 78.46 | 9.614 | 98.50 | 历史 2.13×（eager） † | 80.59 | 10.019 | 94.63 | 历史 2.15×（eager） | 77.06 | 9.351 | 101.20 | 未测 |
| LoopSpec | 69.50 | 4.564 | 197.22 | 历史 2.39× | 68.70 † | 4.649 † | 194.00 † | 历史 2.38× † | 74.20 | 4.397 | 202.37 | 未测 |
| CopyLoop | 82.32 | 4.158 | 209.80 | 历史 2.62× | 81.78 † | 4.033 † | 215.27 † | 历史 2.71× † | 78.22 | 3.136 | 268.73 | 未测 |
| LoopCache | 91.15 | 8.095 | 114.26 | 未测 | 117.32 | 8.651 | 105.26 | 未测 | 87.07 | 8.093 | 114.74 | 未测 |

### ouro-1.4b · batch=2 · 第1次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 86.45 | 8.495 | 219.71 | 未测 | 106.85 | 9.065 | 203.35 | 未测 | 89.41 | 8.519 | 218.56 | 未测 |

### ouro-1.4b · batch=4 · 第1次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 86.02 | 9.031 | 415.27 | 未测 | 121.18 † | 9.704 † | 378.26 † | 未测 | 87.09 | 9.017 | 415.51 | 未测 |

### ouro-1.4b · batch=1 · 第2次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 80.43 | 13.085 | 73.46 | 历史 1.54×（eager） | 81.93 | 13.582 | 70.86 | 历史 1.51×（eager） | 75.41 | 13.171 | 73.22 | 未测 |
| LoopSpec | 73.38 | 6.400 | 144.43 | 历史 1.77× | 72.24 † | 6.580 † | 140.98 † | 历史 1.75× † | 73.79 | 6.436 | 143.62 | 未测 |
| CopyLoop | 77.90 | 5.326 | 169.66 | 历史 2.07× | 75.89 † | 5.181 † | 174.53 † | 历史 2.14× † | 79.11 | 3.909 | 222.37 | 未测 |
| LoopCache | 89.68 | 13.391 | 71.50 | 未测 | 110.39 † | 13.907 † | 68.17 † | 未测 | 86.64 | 13.540 | 70.87 | 未测 |

### ouro-1.4b · batch=2 · 第2次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 91.08 | 13.679 | 140.00 | 未测 | 111.69 | 14.188 | 133.80 | 未测 | 86.41 | 13.817 | 138.79 | 未测 |

### ouro-1.4b · batch=4 · 第2次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 87.95 | 14.315 | 268.68 | 未测 | 111.53 † | 14.846 † | 256.29 † | 未测 | 89.90 | 14.537 | 264.35 | 未测 |

### ouro-2.6b · batch=1 · 第1次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 152.61 | 17.129 | 54.98 | 历史 2.29×（eager） | 152.54 | 17.871 | 52.84 | 历史 2.30×（eager） | 150.02 | 16.768 | 56.15 | 未测 |
| LoopSpec | 144.98 | 7.772 | 113.05 | 历史 2.73× | 142.68 † | 7.956 † | 111.03 † | 历史 2.70× † | 134.90 | 7.438 | 118.57 | 未测 |
| CopyLoop | 132.40 | 6.278 | 137.56 | 历史 3.22× | 133.95 | 5.916 | 144.32 | 历史 3.43× | 134.40 | 3.637 | 214.68 | 未测 |
| LoopCache | 174.26 | 14.616 | 63.04 | 未测 | 212.77 | 15.275 | 59.45 | 未测 | 169.15 | 14.878 | 62.14 | 未测 |

### ouro-2.6b · batch=2 · 第1次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 173.96 | 15.568 | 118.97 | 未测 | 214.77 | 16.214 | 112.56 | 未测 | 169.21 | 15.693 | 118.34 | 未测 |

### ouro-2.6b · batch=4 · 第1次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 167.77 | 16.497 | 226.27 | 未测 | 217.73 † | 17.317 † | 211.73 † | 未测 | 170.09 | 16.752 | 222.86 | 未测 |

### ouro-2.6b · batch=1 · 第2次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 157.70 | 24.996 | 38.42 | 历史 1.48×（eager） | 158.99 | 25.795 | 37.24 | 历史 1.48×（eager） | 157.87 | 25.255 | 38.04 | 未测 |
| LoopSpec | 127.72 | 11.928 | 77.89 | 历史 1.85× | 124.31 | 12.165 | 76.69 | 历史 1.83× | 134.23 | 12.085 | 76.67 | 未测 |
| CopyLoop | 136.93 | 8.846 | 101.60 | 历史 2.40× | 139.85 † | 8.026 † | 110.44 † | 历史 2.64× † | 129.62 | 4.833 | 172.18 | 未测 |
| LoopCache | 178.83 | 25.422 | 37.58 | 未测 | 223.14 † | 26.338 † | 35.86 † | 未测 | 176.16 | 25.941 | 36.88 | 未测 |

### ouro-2.6b · batch=2 · 第2次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 175.67 | 25.972 | 73.69 | 未测 | 223.69 | 26.770 | 70.61 | 未测 | 171.95 | 26.303 | 72.87 | 未测 |

### ouro-2.6b · batch=4 · 第2次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 172.08 | 27.173 | 141.36 | 未测 | 223.56 † | 28.222 † | 134.41 † | 未测 | 173.42 | 27.796 | 138.25 | 未测 |

### huginn-3.5b · batch=1 · 第8次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 134.14 † | 38.233 † | 25.65 † | 未测 | 173.00 † | 36.383 † | 26.70 † | 未测 | 153.21 † | 32.201 † | 30.17 † | 未测 |
| LoopSpec | 146.35 † | 33.849 † | 28.79 † | 未测 | 181.25 † | 29.017 † | 33.09 † | 未测 | 162.09 † | 25.543 † | 37.58 † | 未测 |
| CopyLoop | 157.49 † | 22.316 † | 42.79 † | 未测 | 187.67 † | 19.006 † | 49.19 † | 未测 | 172.35 † | 15.000 † | 61.62 † | 未测 |
| LoopCache | 135.28 † | 56.367 † | 17.54 † | 未测 | 183.62 † | 57.174 † | 17.19 † | 未测 | 155.33 † | 52.097 † | 18.90 † | 未测 |

### huginn-3.5b · batch=2 · 第8次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 165.85 † | 59.218 † | 33.31 † | 未测 | 250.04 † | 59.544 † | 32.76 † | 未测 | 207.43 † | 54.907 † | 35.65 † | 未测 |

### huginn-3.5b · batch=4 · 第8次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 231.97 † | 64.331 † | 60.94 † | 未测 | 405.64 † | 65.747 † | 58.48 † | 未测 | 330.22 † | 59.258 † | 65.17 † | 未测 |

### huginn-3.5b · batch=1 · 第16次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 130.51 † | 50.622 † | 19.51 † | 未测 | 167.34 † | 49.999 † | 19.64 † | 未测 | 152.11 † | 49.488 † | 19.88 † | 未测 |
| LoopSpec | 146.35 † | 42.661 † | 23.00 † | 未测 | 178.34 † | 42.582 † | 22.91 † | 未测 | 162.76 † | 41.755 † | 23.42 † | 未测 |
| CopyLoop | 152.97 † | 28.464 † | 33.97 † | 未测 | 179.17 † | 27.612 † | 34.73 † | 未测 | 164.22 † | 22.983 † | 41.51 † | 未测 |
| LoopCache | 139.34 † | 96.800 † | 10.29 † | 未测 | 187.48 † | 97.430 † | 10.19 † | 未测 | 154.44 † | 95.301 † | 10.44 † | 未测 |

### huginn-3.5b · batch=2 · 第16次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 164.67 † | 98.525 † | 20.19 † | 未测 | 250.11 † | 99.327 † | 19.90 † | 未测 | 206.89 † | 98.109 † | 20.21 † | 未测 |

### huginn-3.5b · batch=4 · 第16次循环后采样

| 方法 | GSM8K TTFT | GSM8K TPOT | GSM8K tok/s | GSM8K AR 加速比 | MATH-500 TTFT | MATH-500 TPOT | MATH-500 tok/s | MATH-500 AR 加速比 | HumanEval TTFT | HumanEval TPOT | HumanEval tok/s | HumanEval AR 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WFD CUDA Graph | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopSpec | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| CopyLoop | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| LoopCache | 234.92 † | 104.165 † | 38.03 † | 未测 | 414.76 † | 104.980 † | 37.24 † | 未测 | 338.64 † | 102.700 † | 38.26 † | 未测 |

[各表完整 CSV](benchmarks/a800_20261125/unified_comparison.csv)；[batch=1 测量与校验](benchmarks/latency_ouro_20261125/summary.json)、[延迟审计](benchmarks/latency_ouro_20261125/audit.json)、[历史 batch=2/4 吞吐来源](benchmarks/a800_20261125/comparison.csv)。复现汇总：加载 `scripts/project_env.sh` 后运行 `.venvs/tools/bin/python scripts/publish_a800_comparison.py`。

[Huginn / HumanEval 新测量汇总](benchmarks/huginn_humaneval_20261126/summary.json)、[完整性与来源审计](benchmarks/huginn_humaneval_20261126/audit.json)、[Huginn 模型与适配源码哈希](benchmarks/huginn_humaneval_20261126/provenance.json)。

<!-- a800:comparison:end -->

<!-- a800:expanded:start -->

<a id="huginn-humaneval"></a>

## Huginn / HumanEval 实验与一致性审计（2026-11-26）

本轮报告采用 1140 条正式投机请求、76 个方法/模型/深度/batch/数据集结果，分 44 个运行任务执行。另测 Huginn 15 条、Ouro HumanEval 10 条独立 HF 参考请求；Ouro 数学 batch 补测复用已验证的旧参考。与此前 32 个 batch=1 延迟结果合并后，主表覆盖 108 个受支持结果，按 18 张分组表展示 54 个模型/深度/batch/数据集组合；每个受支持格子均有同轮实测的三项指标。

Huginn 完整循环 32、分别在第8次或第16次循环后采样草稿、BF16；CopyLoop k=6、shallow 截断、chain flatten、W_CAP=80；服务 KV 池 120000 槽位、mem_fraction_static=0.85、逻辑上下文 2048、seed=20261125。官方约 15.65 GB FP32 权重原样保存，运行时转为 BF16。各方法共用固定 seed 的 FP32 截断正态位置状态库，在初始化/预热期间创建，再转为 BF16；请求内只按绝对 token 位置索引。LoopSpec 的 Huginn 模型层从固定 CopyLoop 后端移植，调度器仍使用 LoopSpec；所有适配位于 bench/ 和 local/ 副本，未改写上游 submodule。

Huginn 的 36 个结果组状态为 `{"correctness_failed": 36}`。结构检查通过不表示完整 token 序列一致；带 † 的组保留测量值、排除严格速度排名。Ouro HumanEval 的 24 个结果组中，24 个通过全部参考序列检查。HumanEval 为固定版本的函数补全提示词，各取前 5 题；这轮没有执行生成代码或统计 pass@1。

HumanEval 的两道 Ouro 题目在不同 tokenizer 版本下得到不同的输入 token 切分。原先 120 条服务请求已保留但排除出主表；LoopSpec/CopyLoop 使用独立 HF 环境生成的固定 token ID 重跑，本表全部请求均以模型 manifest、样本 ID 和输入 token 哈希匹配参考，覆盖率为 100%。新增可选 canonical_input_ids 输入路径不影响已完成的 Huginn；记录的测量源码哈希与重建补丁随 provenance 发布。

针对 Huginn 主实验中与 HF 不一致的样本，每个深度/数据集选 1 题，追加三路径共 18 条完整 128-token 诊断请求。CUDA Graph 与相同 adapter eager 的 6 对输出、真实接受/拒绝/回滚和 R 调用计数完全一致；graph 输出同时复现主实验。各路径的参考匹配数为 `{"eager": 0, "graph_adapter_eager": 0, "cuda_graph": 0}`（每路径 6 条选中的分歧样本）。该对照支持这些样本的分歧并非由 graph replay 单独引入，尚未逐一定位其他数值或适配差异的原因。诊断耗时不进入主性能表。

Huginn WFD 仅捕获真实 R 计算，保留真实接受、拒绝和回滚；prefill、P/C 和调度仍为 eager。R 使用作者 HuginnGraphAdapter 的 aten Flash varlen 路径，P/C 使用配置中的 torch 后端；LoopCache 为 flash prefill 与原生 Triton decode，LoopSpec/CopyLoop 为原生 Triton 服务后端。预热覆盖全部固定样本；正式 WFD 请求新增捕获耗时均为 0。首轮沿用 8192 KV 池导致的失败请求保留在本机 `huginn/` 目录，正式汇总仅使用扩大 KV 池后的 `huginn_bank_v2/`，不混入失败运行。

[新结果及逐组校验](benchmarks/huginn_humaneval_20261126/summary.json)、[数据版本/请求与参考哈希审计](benchmarks/huginn_humaneval_20261126/audit.json)、[模型、配置与适配源码](benchmarks/huginn_humaneval_20261126/provenance.json)、[图模式控制验证](benchmarks/huginn_humaneval_20261126/graph_validation.json)。复现入口见 [运行说明](running.md#huginn-humaneval)。原始输出、详细分歧和失败日志留在本机 results/，未纳入 Git。

<!-- a800:expanded:end -->

<!-- a800:depth_probe:start -->

<a id="depth-maturity"></a>

## Huginn 深层前缀机制验证（2026-11-26）

对 Huginn 做完整模型轨迹上的 Q/K/V 成熟度与前缀通道替换对照：GSM8K 12 题、MATH-500/HumanEval 各 5 题，共 1386 个预测位置。固定输入与初始状态，只替换已验证前缀；当前 token 和未来位置不读取目标深层 K/V。

本组样本复现两条定性规律：第一循环平均 Q/K/V 相似度为 0.760/0.810/0.465，22/22 题均为 Q、K 高于 V。深度 1 仅换成熟 V 将预测一致率由 48.48% 提高到 60.97%（+12.48 个百分点，按题目配对 95% CI [+9.45,+15.80]）；仅换 K 为 49.28%，未显示同等收益。

[完整机制报告](depth_maturity_probe.md)、[汇总 CSV](benchmarks/depth_maturity_20261126/summary.csv)、[原始记录审计](benchmarks/depth_maturity_20261126/audit.json)。这组测量不替换性能表，也不表示已复现 DAS-Wave 加速。

<!-- a800:depth_probe:end -->

<!-- a800:native_ar_diagnosis:start -->

<a id="huginn-native-ar"></a>

## Huginn 同框架 AR / draft 正确性复核（2026-11-27）

先前 HF 检查是跨框架参考，不能单凭该差异判断投机逻辑。已补跑每种框架自己的完整深度 AR，每方法 15 题、128 token、相同 BF16 权重/输入/位置初始化。WFD、LoopSpec、CopyLoop 使用现有无 draft 入口；LoopCache 使用原生行运算与 indexed Triton 的单位置全深度适配，不称为原项目公开 AR 接口。

| 方法 | depth=8：与自身 AR 完整一致 | depth=16：与自身 AR 完整一致 | 自身 AR 与 HF 完整一致 |
| --- | ---: | ---: | ---: |
| wfd | 8/15 | 10/15 | 12/15 |
| loopspec | 6/15 | 7/15 | 5/15 |
| copyloop | 7/15 | 8/15 | 5/15 |
| loopcache | 7/15 | 10/15 | 9/15 |

仍存在同框架完整序列差异；已定位的 WFD 首次分歧为并列/近似并列 logits 的排序变化，实际决策均等于自身 argmax。三个样本的六个 FP32 eager AR/draft 对照全部一致；该对照也改变了 attention 执行内核，不能单独隔离精度与 kernel 的贡献。尚未把 LoopSpec、CopyLoop、LoopCache 全部分歧逐一归因。历史 HF 标记保留，同框架检查与之分开呈现。

[完整诊断与 logits 证据](huginn_correctness_diagnosis.md)、[逐题 AR/draft 对比](benchmarks/huginn_native_ar_20261127/native_comparisons.csv)。

<!-- a800:native_ar_diagnosis:end -->

<!-- a800:ifm_moe_acceptance:start -->

<a id="ifm-moe-acceptance"></a>

## IFM MoE Huginn / LoopSpec 接收率（2026-11-27）

使用 IFM 官方 8.78B MoE Huginn（25 专家、top-2、8 循环）与未修改的 LoopSpec 调度器，适配原生层计算及逻辑 KV。以下为接收率诊断，lane 逐个执行，不作为主表 SGLang/CUDA Graph 加速结果。每数据集 5 题，每题 128 token。

| 数据集 | 第1次循环后采样 | 第2次循环后采样 | 第4次循环后采样 | 第1次和第4次循环后采样，联合接收率 |
| --- | ---: | ---: | ---: | ---: |
| gsm8k | 26.93% | 26.61% | 36.06% | 44.09% |
| math500 | 23.15% | 19.21% | 23.62% | 35.43% |
| humaneval | 25.51% | 25.83% | 30.08% | 39.69% |

60/60 条投机序列与自身完整深度 AR 完全一致。分母为实际完成最终验证的位置，排除 prefill 首 token 与未验证的废弃分支。
官方 BF16 整段重算的前缀 argmax 核对为 44/45；关闭 TF32 的 FP32 控制为 12/12。

[协议、逐项计数与适配限制](ifm_moe_loopspec_acceptance.md)。

<!-- a800:ifm_moe_acceptance:end -->

<!-- a800:ifm_moe_suite:start -->

<a id="ifm-moe-suite"></a>

## 四种 IFM loop MoE / 相同相对草稿深度接收率（2026-11-27）

在相同输入、相同算子后端上测试四种 IFM MoE 结构。每数据集 5 题、每题固定 128 token。草稿采样时机与完整验证时机逐模型列在下表；Huginn 在本轮重新测量第2次、第4次循环后采样，第8次循环后完整验证。

| 模型 | 草稿采样与完整验证时机 | GSM8K 联合 | MATH-500 联合 | HumanEval 联合 | 合计联合 |
| --- | --- | ---: | ---: | ---: | ---: |
| MoE Ouro | x1 第1次、x2 第2次循环后采样；第4次循环后完整验证 | 19.21% | 11.50% | 18.27% | 16.33% |
| MoE Middle | x1 第2次、x2 第4次循环后采样；第8次循环后完整验证 | 49.76% | 59.53% | 60.79% | 56.69% |
| MoE Middle + input injection | x1 第2次、x2 第4次循环后采样；第8次循环后完整验证 | 41.42% | 44.41% | 41.26% | 42.36% |
| MoE Huginn | x1 第2次、x2 第4次循环后采样；第8次循环后完整验证 | 40.16% | 29.45% | 36.69% | 35.43% |

180/180 条投机序列与各模型自身无 draft AR 完全一致。本节只比较接收率，不报告加速比；模型来自同一 IFM 系列，不能据此单独归因 MoE。

[逐项计数、精度核对与适配限制](ifm_moe_suite_acceptance.md)。

<!-- a800:ifm_moe_suite:end -->

<!-- a800:deeper_draft:start -->

<a id="deeper-draft"></a>

## Dense / MoE 加深草稿的接收率（2026-11-27）

同轮测试三个 dense、四个 MoE 模型，每数据集 5 题、128 token、greedy。完整验证的循环次数不变，将两个草稿的采样时机移到更后的循环；lane 逐个执行，只报告接收率。表中“第N次”均表示第N次循环后采样。

| 模型 | 完整验证 | 原草稿采样时机 | 原联合接收率 | 加深后草稿采样时机 | 加深后联合接收率 | 变化 |
| --- | --- | --- | ---: | --- | ---: | ---: |
| ouro-1.4b | 第4次循环后 | x1 第1次、x2 第2次循环后采样 | 95.54% | x1 第2次、x2 第3次循环后采样 | 98.16% | +2.62 pp |
| ouro-2.6b | 第4次循环后 | x1 第1次、x2 第2次循环后采样 | 97.48% | x1 第2次、x2 第3次循环后采样 | 99.11% | +1.63 pp |
| huginn-3.5b | 第32次循环后 | x1 第8次、x2 第16次循环后采样 | 98.22% | x1 第16次、x2 第24次循环后采样 | 99.21% | +1.00 pp |
| ifm-ouro | 第4次循环后 | x1 第1次、x2 第2次循环后采样 | 16.33% | x1 第2次、x2 第3次循环后采样 | 42.20% | +25.88 pp |
| ifm-middle | 第8次循环后 | x1 第2次、x2 第4次循环后采样 | 56.69% | x1 第4次、x2 第6次循环后采样 | 87.56% | +30.87 pp |
| ifm-middle_injection | 第8次循环后 | x1 第2次、x2 第4次循环后采样 | 42.36% | x1 第4次、x2 第6次循环后采样 | 68.24% | +25.88 pp |
| ifm-huginn | 第8次循环后 | x1 第2次、x2 第4次循环后采样 | 35.43% | x1 第4次、x2 第6次循环后采样 | 65.41% | +29.97 pp |

525/525 条投机序列与自身 AR 完全一致，Dense 原始完整 forward 控制 45/45 一致。

[各深度、数据集计数及执行口径](deeper_draft_acceptance.md)。

<!-- a800:deeper_draft:end -->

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
| 参数 | greedy、FP16、分别在第1次或第2次循环后采样草稿、batch 1/2/4 |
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

| 模型 | 草稿采样时机 | batch | WFD（engine） | LoopSpec（client） | CopyLoop（client） | LoopCache（engine） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ouro-1.4b | 第1次循环后采样 | 1 | 26.93 (2.13×) † | 197.28 (2.39×) | 214.89 (2.62×) | 114.11 |
| ouro-1.4b | 第1次循环后采样 | 2 | 50.97 (2.83×) | 不支持 | 不支持 | 217.92 |
| ouro-1.4b | 第1次循环后采样 | 4 | 102.67 (2.82×) † | 不支持 | 不支持 | 411.88 |
| ouro-1.4b | 第2次循环后采样 | 1 | 19.97 (1.54×) | 145.67 (1.77×) | 169.93 (2.07×) | 71.41 |
| ouro-1.4b | 第2次循环后采样 | 2 | 31.38 (1.84×) | 不支持 | 不支持 | 140.93 |
| ouro-1.4b | 第2次循环后采样 | 4 | 66.98 (1.86×) † | 不支持 | 不支持 | 267.26 |
| ouro-2.6b | 第1次循环后采样 | 1 | 15.88 (2.29×) | 116.34 (2.73×) | 136.51 (3.22×) | 62.62 |
| ouro-2.6b | 第1次循环后采样 | 2 | 27.54 (3.18×) | 不支持 | 不支持 | 119.43 |
| ouro-2.6b | 第1次循环后采样 | 4 | 55.11 (3.21×) | 不支持 | 不支持 | 225.78 |
| ouro-2.6b | 第2次循环后采样 | 1 | 10.19 (1.48×) | 78.57 (1.85×) | 102.04 (2.40×) | 37.59 |
| ouro-2.6b | 第2次循环后采样 | 2 | 16.50 (1.80×) | 不支持 | 不支持 | 74.10 |
| ouro-2.6b | 第2次循环后采样 | 4 | 35.23 (2.03×) | 不支持 | 不支持 | 140.64 |

#### math500

| 模型 | 草稿采样时机 | batch | WFD（engine） | LoopSpec（client） | CopyLoop（client） | LoopCache（engine） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ouro-1.4b | 第1次循环后采样 | 1 | 27.13 (2.15×) | 194.20 (2.38×) † | 220.02 (2.71×) † | 105.41 |
| ouro-1.4b | 第1次循环后采样 | 2 | 50.78 (2.82×) † | 不支持 | 不支持 | 201.99 |
| ouro-1.4b | 第1次循环后采样 | 4 | 101.24 (2.79×) † | 不支持 | 不支持 | 378.20 † |
| ouro-1.4b | 第2次循环后采样 | 1 | 19.31 (1.51×) | 141.89 (1.75×) † | 174.04 (2.14×) † | 68.17 † |
| ouro-1.4b | 第2次循环后采样 | 2 | 30.90 (1.81×) | 不支持 | 不支持 | 134.01 |
| ouro-1.4b | 第2次循环后采样 | 4 | 65.68 (1.82×) † | 不支持 | 不支持 | 255.06 † |
| ouro-2.6b | 第1次循环后采样 | 1 | 15.91 (2.30×) | 113.96 (2.70×) † | 143.97 (3.43×) | 58.95 |
| ouro-2.6b | 第1次循环后采样 | 2 | 27.17 (3.14×) | 不支持 | 不支持 | 112.96 |
| ouro-2.6b | 第1次循环后采样 | 4 | 54.27 (3.19×) | 不支持 | 不支持 | 211.65 † |
| ouro-2.6b | 第2次循环后采样 | 1 | 10.19 (1.48×) | 77.11 (1.83×) | 111.39 (2.64×) † | 35.94 † |
| ouro-2.6b | 第2次循环后采样 | 2 | 16.29 (1.78×) † | 不支持 | 不支持 | 71.13 |
| ouro-2.6b | 第2次循环后采样 | 4 | 34.78 (2.00×) † | 不支持 | 不支持 | 133.88 † |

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

| 模型 | 草稿采样时机 | 数据集 | 原始 eager tok/s | adapter eager tok/s | graph tok/s | graph 相对同 adapter eager | graph 相对原始 eager |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| ouro-1.4b | 第1次循环后采样 | gsm8k | 28.39 † | 30.55 | 98.36 | 3.22× | 3.46× |
| ouro-1.4b | 第1次循环后采样 | math500 | 28.53 | 30.45 | 94.79 | 3.11× | 3.32× |
| ouro-1.4b | 第2次循环后采样 | gsm8k | 19.47 | 21.81 | 73.59 | 3.37× | 3.78× |
| ouro-1.4b | 第2次循环后采样 | math500 | 19.19 | 21.46 | 71.12 | 3.31× | 3.71× |
| ouro-2.6b | 第1次循环后采样 | gsm8k | 15.19 | 16.19 | 54.77 | 3.38× | 3.61× |
| ouro-2.6b | 第1次循环后采样 | math500 | 15.08 | 16.18 | 52.64 | 3.25× | 3.49× |
| ouro-2.6b | 第2次循环后采样 | gsm8k | 9.96 | 11.26 | 38.85 | 3.45× | 3.90× |
| ouro-2.6b | 第2次循环后采样 | math500 | 9.94 | 11.16 | 37.70 | 3.38× | 3.79× |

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

| 模型 | 草稿采样时机 | 数据集 | 方法 | TTFT（ms） | TPOT（ms/token） | 计时层级 | 校验 |
| --- | ---: | --- | --- | ---: | ---: | --- | --- |
| ouro-1.4b | 第1次循环后采样 | gsm8k | copyloop | 82.32 | 4.158 | client_streaming | 通过 |
| ouro-1.4b | 第1次循环后采样 | gsm8k | loopcache | 91.15 | 8.095 | engine_first_token | 通过 |
| ouro-1.4b | 第1次循环后采样 | gsm8k | loopspec | 69.50 | 4.564 | client_streaming | 通过 |
| ouro-1.4b | 第1次循环后采样 | gsm8k | wfd | 78.46 | 9.614 | engine_first_token | 通过 |
| ouro-1.4b | 第1次循环后采样 | math500 | copyloop | 81.78 | 4.033 | client_streaming | † |
| ouro-1.4b | 第1次循环后采样 | math500 | loopcache | 117.32 | 8.651 | engine_first_token | 通过 |
| ouro-1.4b | 第1次循环后采样 | math500 | loopspec | 68.70 | 4.649 | client_streaming | † |
| ouro-1.4b | 第1次循环后采样 | math500 | wfd | 80.59 | 10.019 | engine_first_token | 通过 |
| ouro-1.4b | 第2次循环后采样 | gsm8k | copyloop | 77.90 | 5.326 | client_streaming | 通过 |
| ouro-1.4b | 第2次循环后采样 | gsm8k | loopcache | 89.68 | 13.391 | engine_first_token | 通过 |
| ouro-1.4b | 第2次循环后采样 | gsm8k | loopspec | 73.38 | 6.400 | client_streaming | 通过 |
| ouro-1.4b | 第2次循环后采样 | gsm8k | wfd | 80.43 | 13.085 | engine_first_token | 通过 |
| ouro-1.4b | 第2次循环后采样 | math500 | copyloop | 75.89 | 5.181 | client_streaming | † |
| ouro-1.4b | 第2次循环后采样 | math500 | loopcache | 110.39 | 13.907 | engine_first_token | † |
| ouro-1.4b | 第2次循环后采样 | math500 | loopspec | 72.24 | 6.580 | client_streaming | † |
| ouro-1.4b | 第2次循环后采样 | math500 | wfd | 81.93 | 13.582 | engine_first_token | 通过 |
| ouro-2.6b | 第1次循环后采样 | gsm8k | copyloop | 132.40 | 6.278 | client_streaming | 通过 |
| ouro-2.6b | 第1次循环后采样 | gsm8k | loopcache | 174.26 | 14.616 | engine_first_token | 通过 |
| ouro-2.6b | 第1次循环后采样 | gsm8k | loopspec | 144.98 | 7.772 | client_streaming | 通过 |
| ouro-2.6b | 第1次循环后采样 | gsm8k | wfd | 152.61 | 17.129 | engine_first_token | 通过 |
| ouro-2.6b | 第1次循环后采样 | math500 | copyloop | 133.95 | 5.916 | client_streaming | 通过 |
| ouro-2.6b | 第1次循环后采样 | math500 | loopcache | 212.77 | 15.275 | engine_first_token | 通过 |
| ouro-2.6b | 第1次循环后采样 | math500 | loopspec | 142.68 | 7.956 | client_streaming | † |
| ouro-2.6b | 第1次循环后采样 | math500 | wfd | 152.54 | 17.871 | engine_first_token | 通过 |
| ouro-2.6b | 第2次循环后采样 | gsm8k | copyloop | 136.93 | 8.846 | client_streaming | 通过 |
| ouro-2.6b | 第2次循环后采样 | gsm8k | loopcache | 178.83 | 25.422 | engine_first_token | 通过 |
| ouro-2.6b | 第2次循环后采样 | gsm8k | loopspec | 127.72 | 11.928 | client_streaming | 通过 |
| ouro-2.6b | 第2次循环后采样 | gsm8k | wfd | 157.70 | 24.996 | engine_first_token | 通过 |
| ouro-2.6b | 第2次循环后采样 | math500 | copyloop | 139.85 | 8.026 | client_streaming | † |
| ouro-2.6b | 第2次循环后采样 | math500 | loopcache | 223.14 | 26.338 | engine_first_token | † |
| ouro-2.6b | 第2次循环后采样 | math500 | loopspec | 124.31 | 12.165 | client_streaming | 通过 |
| ouro-2.6b | 第2次循环后采样 | math500 | wfd | 158.99 | 25.795 | engine_first_token | 通过 |

[完整 CSV](benchmarks/latency_ouro_20261125/summary.csv)、[汇总/校验信息](benchmarks/latency_ouro_20261125/summary.json) 和 [完整性审计](benchmarks/latency_ouro_20261125/audit.json)。原始记录位于本机 results/latency_ouro_pilot/main，未纳入 Git。Huginn 与 HumanEval 的新测量及严格一致性限制见[统一主表](#comparison)和[扩展审计](#huginn-humaneval)。

<!-- a800:latency:end -->

</details>

<!-- a800:expanded_counters:start -->

<a id="speculation-counters-all"></a>

## 三模型 / 三数据集投机命中统计（2026-11-26）

覆盖 Ouro-1.4B/2.6B 与 Huginn-3.5B，GSM8K/MATH-500/HumanEval 各固定前 5 题；greedy、batch=1、128 输出 token、每题 3 次重复。Ouro 为 FP16、完整 4 循环，分别在第1次或第2次循环后采样草稿；Huginn 为 BF16、完整 32 循环，分别在第8次或第16次循环后采样草稿、统一位置状态库。CopyLoop k=6、匹配后缀 1–4 token；WFD 使用真实 CUDA Graph 接受/拒绝路径。

报告采用 945 条请求：225 条新增诊断、720 条复用；各类为单候选 LoopSpec 270、双候选 LoopSpec 135、WFD 270、CopyLoop 270。新计数只在本地后端副本增加 CPU 整数操作；CopyLoop 全部 270 条输出及既有计数与对应性能运行逐项一致。所有输入 token ID 与参考哈希一致。包含与 HF 完整序列有差异的请求，用于解释解码事件；命中率不等于任务准确率，诊断耗时不替换性能表。

不同方法和单/双候选模式可能生成不同的完整序列；每组命中率来自该路径的实际解码事件，不能视作同一预定 token 轨迹上的受控算法对比。

### 按模型汇总

LoopSpec 本表为双候选模式（Ouro：x1 第1次、x2 第2次循环后采样；Huginn：x1 第8次、x2 第16次循环后采样）；WFD/CopyLoop 合并该模型的两个独立草稿深度。各比例按事件计数相除，不平均百分比。

| 模型 | 双候选 x1 失败 | x1 失败后 x2 命中 | x2 总体预测失败 | x2 条件验证失败 | x2 实际启动 / 二级读出 | WFD 拒绝 | CopyLoop 平均拷贝命中 m | 有拷贝比较时平均 m | 验证后重启 |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| ouro-1.4b | 615/5715 = 10.76% | 360/615 = 58.54% | 342/5715 = 5.98% | 87/447 = 19.46% | 666/7119 = 9.36% | 954/11430 = 8.35% | 0.5421 | 2.6373 | 951/7353 = 12.93% |
| ouro-2.6b | 393/5715 = 6.88% | 243/393 = 61.83% | 195/5715 = 3.41% | 42/285 = 14.74% | 390/6579 = 5.93% | 570/11430 = 4.99% | 0.8990 | 3.4335 | 582/5937 = 9.80% |
| huginn-3.5b | 543/5715 = 9.50% | 417/543 = 76.80% | 174/5715 = 3.04% | 42/459 = 9.15% | 621/6879 = 9.03% | 564/11430 = 4.93% | 0.8147 | 3.3058 | 636/6240 = 10.19% |

### LoopSpec 双候选：按数据集

x2 总体预测失败覆盖所有最终 lane 的二级预测；条件失败只覆盖 x1 失败且存在不同 x2 的验证。启动统计候选子分支实际进入 pre/GPU 计算的次数，分母为二级读出机会；不把读出、候选产生或最终验证数当作启动数。

| 模型 | 数据集 | x1、x2 草稿采样时机 | x1 失败 | x1 失败后 x2 命中 | x2 总体预测失败 | x2 条件验证失败 | x2 分支启动 / 二级读出 | x2 验证 / 最终验证 | x1 失败且无可验证 x2 | 参考完全一致请求 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ouro-1.4b | gsm8k | x1 第1次、x2 第2次循环后采样 | 219/1905 = 11.50% | 147/219 = 67.12% | 102/1905 = 5.35% | 21/168 = 12.50% | 240/2394 = 10.03% | 168/1905 = 8.82% | 51/219 = 23.29% | 15/15 |
| ouro-1.4b | math500 | x1 第1次、x2 第2次循环后采样 | 222/1905 = 11.65% | 114/222 = 51.35% | 141/1905 = 7.40% | 33/147 = 22.45% | 234/2415 = 9.69% | 147/1905 = 7.72% | 75/222 = 33.78% | 12/15 |
| ouro-1.4b | humaneval | x1 第1次、x2 第2次循环后采样 | 174/1905 = 9.13% | 99/174 = 56.90% | 99/1905 = 5.20% | 33/132 = 25.00% | 192/2310 = 8.31% | 132/1905 = 6.93% | 42/174 = 24.14% | 15/15 |
| ouro-2.6b | gsm8k | x1 第1次、x2 第2次循环后采样 | 141/1905 = 7.40% | 99/141 = 70.21% | 51/1905 = 2.68% | 3/102 = 2.94% | 129/2199 = 5.87% | 102/1905 = 5.35% | 39/141 = 27.66% | 15/15 |
| ouro-2.6b | math500 | x1 第1次、x2 第2次循环后采样 | 147/1905 = 7.72% | 81/147 = 55.10% | 75/1905 = 3.94% | 15/96 = 15.62% | 129/2223 = 5.80% | 96/1905 = 5.04% | 51/147 = 34.69% | 12/15 |
| ouro-2.6b | humaneval | x1 第1次、x2 第2次循环后采样 | 105/1905 = 5.51% | 63/105 = 60.00% | 69/1905 = 3.62% | 24/87 = 27.59% | 132/2157 = 6.12% | 87/1905 = 4.57% | 18/105 = 17.14% | 15/15 |
| huginn-3.5b | gsm8k | x1 第8次、x2 第16次循环后采样 | 309/1905 = 16.22% | 222/309 = 71.84% | 111/1905 = 5.83% | 33/255 = 12.94% | 363/2577 = 14.09% | 255/1905 = 13.39% | 54/309 = 17.48% | 0/15 |
| huginn-3.5b | math500 | x1 第8次、x2 第16次循环后采样 | 183/1905 = 9.61% | 153/183 = 83.61% | 48/1905 = 2.52% | 9/162 = 5.56% | 210/2295 = 9.15% | 162/1905 = 8.50% | 21/183 = 11.48% | 6/15 |
| huginn-3.5b | humaneval | x1 第8次、x2 第16次循环后采样 | 51/1905 = 2.68% | 42/51 = 82.35% | 15/1905 = 0.79% | 0/42 = 0.00% | 48/2007 = 2.39% | 42/1905 = 2.20% | 9/51 = 17.65% | 9/15 |

### 单候选、WFD 与 CopyLoop：按深度 / 数据集

LoopSpec 此表为性能矩阵中的 x1-only 模式，x2 禁用（x2 失败率分母为 0）。CopyLoop 平均 m 含零；‘有比较时 m’仅以实际发生拷贝比较的 block 为分母，仍包含比较失败。每个请求 prefill 首 token 不计入解码验证分母。

| 模型 | 草稿采样时机 | 数据集 | LoopSpec x1 失败 | WFD 验证失败 | CopyLoop 平均 m | 有比较时 m | CopyLoop token 比较失败 | CopyLoop block 比较失败 | 验证后重启 |
| --- | ---: | --- | --- | --- | ---: | ---: | --- | --- | --- |
| ouro-1.4b | 第1次循环后采样 | gsm8k | 219/1905 = 11.50% | 219/1905 = 11.50% | 0.3326 | 1.9157 | 24/501 = 4.79% | 24/249 = 9.64% | 219/1419 = 15.43% |
| ouro-1.4b | 第1次循环后采样 | math500 | 222/1905 = 11.65% | 222/1905 = 11.65% | 0.4769 | 2.2637 | 21/639 = 3.29% | 21/273 = 7.69% | 222/1281 = 17.33% |
| ouro-1.4b | 第1次循环后采样 | humaneval | 174/1905 = 9.13% | 174/1905 = 9.13% | 0.9275 | 3.5698 | 33/954 = 3.46% | 33/258 = 12.79% | 174/978 = 17.79% |
| ouro-1.4b | 第2次循环后采样 | gsm8k | 102/1905 = 5.35% | 102/1905 = 5.35% | 0.3411 | 2.0769 | 9/495 = 1.82% | 9/234 = 3.85% | 99/1410 = 7.02% |
| ouro-1.4b | 第2次循环后采样 | math500 | 141/1905 = 7.40% | 138/1905 = 7.24% | 0.4633 | 2.2444 | 9/615 = 1.46% | 9/270 = 3.33% | 138/1293 = 10.67% |
| ouro-1.4b | 第2次循环后采样 | humaneval | 99/1905 = 5.20% | 99/1905 = 5.20% | 0.9392 | 3.7683 | 15/942 = 1.59% | 15/246 = 6.10% | 99/972 = 10.19% |
| ouro-2.6b | 第1次循环后采样 | gsm8k | 141/1905 = 7.40% | 138/1905 = 7.24% | 0.4699 | 2.4756 | 12/621 = 1.93% | 12/246 = 4.88% | 141/1281 = 11.01% |
| ouro-2.6b | 第1次循环后采样 | math500 | 147/1905 = 7.72% | 144/1905 = 7.56% | 0.7124 | 2.6238 | 18/813 = 2.21% | 18/303 = 5.94% | 147/1101 = 13.35% |
| ouro-2.6b | 第1次循环后采样 | humaneval | 105/1905 = 5.51% | 105/1905 = 5.51% | 2.1176 | 5.1429 | 9/1305 = 0.69% | 9/252 = 3.57% | 102/597 = 17.09% |
| ouro-2.6b | 第2次循环后采样 | gsm8k | 48/1905 = 2.52% | 48/1905 = 2.52% | 0.4836 | 2.5875 | 3/624 = 0.48% | 3/240 = 1.25% | 48/1269 = 3.78% |
| ouro-2.6b | 第2次循环后采样 | math500 | 69/1905 = 3.62% | 69/1905 = 3.62% | 0.7330 | 2.7172 | 3/810 = 0.37% | 3/297 = 1.01% | 75/1086 = 6.91% |
| ouro-2.6b | 第2次循环后采样 | humaneval | 66/1905 = 3.46% | 66/1905 = 3.46% | 2.0874 | 5.3750 | 3/1293 = 0.23% | 3/240 = 1.25% | 69/603 = 11.44% |
| huginn-3.5b | 第8次循环后采样 | gsm8k | 318/1905 = 16.69% | 216/1905 = 11.34% | 0.7701 | 3.6579 | 18/852 = 2.11% | 18/228 = 7.89% | 231/1068 = 21.63% |
| huginn-3.5b | 第8次循环后采样 | math500 | 171/1905 = 8.98% | 159/1905 = 8.35% | 0.9907 | 3.3125 | 24/978 = 2.45% | 24/288 = 8.33% | 168/948 = 17.72% |
| huginn-3.5b | 第8次循环后采样 | humaneval | 69/1905 = 3.62% | 60/1905 = 3.15% | 0.9333 | 3.3478 | 6/930 = 0.65% | 6/276 = 2.17% | 51/975 = 5.23% |
| huginn-3.5b | 第16次循环后采样 | gsm8k | 75/1905 = 3.94% | 75/1905 = 3.94% | 0.6333 | 3.3836 | 18/759 = 2.37% | 18/219 = 8.22% | 99/1155 = 8.57% |
| huginn-3.5b | 第16次循环后采样 | math500 | 60/1905 = 3.15% | 36/1905 = 1.89% | 0.6852 | 2.7553 | 6/783 = 0.77% | 6/282 = 2.13% | 72/1119 = 6.43% |
| huginn-3.5b | 第16次循环后采样 | humaneval | 24/1905 = 1.26% | 18/1905 = 0.94% | 0.9364 | 3.4719 | 3/930 = 0.32% | 3/267 = 1.12% | 15/975 = 1.54% |

### CopyLoop 命中长度与分母

| 模型 | m>0 时平均命中 | 没有拷贝比较的验证 | 平均实际提交（含 gold/修正） | 命中长度直方图 m:次数 |
| --- | ---: | --- | ---: | --- |
| ouro-1.4b | 2.7172 | 5913/7443 = 79.44% | 1.5357 | {"0": 5958, "1": 645, "2": 267, "3": 111, "4": 87, "5": 75, "6": 300} |
| ouro-2.6b | 3.5136 | 4449/6027 = 73.82% | 1.8965 | {"0": 4485, "1": 483, "2": 195, "3": 126, "4": 87, "5": 87, "6": 564} |
| huginn-3.5b | 3.3905 | 4770/6330 = 75.36% | 1.8057 | {"0": 4809, "1": 486, "2": 198, "3": 162, "4": 102, "5": 57, "6": 516} |

重启率分母为 continues+restarts，排除每个请求最后一次无需续用分支的验证。token/block 比较失败只统计实际提交路径；m=0 可能是没有拷贝比较，不能直接当作失败。原生 first_reject/final lane 还包含无独立 x1 和未提交的并行结果，不能当作严格候选匹配失败率。重复请求及同序列事件不是独立样本，这些事件频率不提供总体置信区间。

[完整计数 CSV](benchmarks/speculation_huginn_humaneval_20261126/counters.csv)、[逐组统计、分母、参考匹配数及来源哈希](benchmarks/speculation_huginn_humaneval_20261126/summary.json)。原始补测位于本机 results/speculation_huginn_humaneval_20261126；脚本为 scripts/run_expanded_speculation.sh 与 scripts/summarize_expanded_speculation.py。下方保留仅 Ouro 数学数据的早期统计，以其原口径解释，不与新增请求重复相加。

<!-- a800:expanded_counters:end -->

<details>
<summary>早期 Ouro / GSM8K、MATH-500 命中统计</summary>

<!-- a800:counters:start -->

<a id="speculation-counters"></a>

## 投机命中与验证失败统计（2026-11-26）

Ouro-1.4B/2.6B；GSM8K/MATH-500 各原始前 5 题；greedy、FP16、batch=1、固定 128 输出 token、每题 3 次重复。以下概率都是本组实测事件频率，按计数求和后相除；重复请求和同一序列内的事件不是独立样本，不能据此推断总体置信区间。

原报告的 LoopSpec 第1次或第2次循环后采样 是两个独立的 x1 深度配置，没有开启 x2。本次另测 `--first 1 --second 2`，用于回答真正双候选模式的统计。双候选共 60 请求，其他每类 120 请求；Wavefront 使用最近报告的真实 CUDA Graph 路径。包含序列参考不一致的配置用于诊断，命中失败不等于输出错误或数学答题错误。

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

原 x1-only 矩阵（包含 x1 分别在第1次或第2次循环后采样）的失败为 1089/15240 = 7.15%。x2 未开启，启动数为 0；x2 验证失败率的分母为 0，不能写成实测 0% 失败。此矩阵与补测深度构成不同，不直接比较混合总比例。

### 2. Wavefront：真实草稿接受与回滚

失败次数/验证次数：**1080/15240 = 7.09%**；回滚 1080 次。分母仅包括真实草稿比较，不包括 prefill 首 token。

| 模型 | 草稿采样时机 | 数据集 | 验证失败 |
| --- | ---: | --- | --- |
| ouro-1.4b | 第1次循环后采样 | gsm8k | 219/1905 = 11.50% |
| ouro-1.4b | 第1次循环后采样 | math500 | 222/1905 = 11.65% |
| ouro-1.4b | 第2次循环后采样 | gsm8k | 102/1905 = 5.35% |
| ouro-1.4b | 第2次循环后采样 | math500 | 138/1905 = 7.24% |
| ouro-2.6b | 第1次循环后采样 | gsm8k | 138/1905 = 7.24% |
| ouro-2.6b | 第1次循环后采样 | math500 | 144/1905 = 7.56% |
| ouro-2.6b | 第2次循环后采样 | gsm8k | 48/1905 = 2.52% |
| ouro-2.6b | 第2次循环后采样 | math500 | 69/1905 = 3.62% |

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

| 模型 | 草稿采样时机 | 数据集 | 平均命中拷贝长度 m | 平均实际提交 | 验证后重启 | 拷贝 token 比较失败 |
| --- | ---: | --- | ---: | ---: | --- | --- |
| ouro-1.4b | 第1次循环后采样 | gsm8k | 0.3326 | 1.3285 | 219/1419 = 15.43% | 24/501 = 4.79% |
| ouro-1.4b | 第1次循环后采样 | math500 | 0.4769 | 1.4699 | 222/1281 = 17.33% | 21/639 = 3.29% |
| ouro-1.4b | 第2次循环后采样 | gsm8k | 0.3411 | 1.3368 | 99/1410 = 7.02% | 9/495 = 1.82% |
| ouro-1.4b | 第2次循环后采样 | math500 | 0.4633 | 1.4564 | 138/1293 = 10.67% | 9/615 = 1.46% |
| ouro-2.6b | 第1次循环后采样 | gsm8k | 0.4699 | 1.4699 | 141/1281 = 11.01% | 12/621 = 1.93% |
| ouro-2.6b | 第1次循环后采样 | math500 | 0.7124 | 1.7070 | 147/1101 = 13.35% | 18/813 = 2.21% |
| ouro-2.6b | 第2次循环后采样 | gsm8k | 0.4836 | 1.4836 | 48/1269 = 3.78% | 3/624 = 0.48% |
| ouro-2.6b | 第2次循环后采样 | math500 | 0.7330 | 1.7302 | 75/1086 = 6.91% | 3/810 = 0.37% |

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

</details>
