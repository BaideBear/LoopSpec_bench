# A800 原生 DECODE：Ouro-1.4B 历史 B=4

2026-11-30，A800 GPU 4（`GPU-deacbfb9-4b41-7164-082e-5cf5961071d8`），Ouro-1.4B FP16、目标深度 4、矩阵草稿档位 1。三个数据集各 5 组历史输入，每组由同一道题的 4 个独立请求组成；每条输出 128 个 greedy token，每组重复 5 次。这是同题副本组批，不是异质请求吞吐。

性能分母是同进程、同物理卡交替计时的共享全深度 AR，端到端吞吐为 40.5–41.1 tok/s。独立 HF AR 只负责逐 token 校验。全部 **675/675** 对计时通过双 AR 和完整组批校验。PackLoop packed/split 均参加正确性核对，单独发布 packed 计时；共享 AR 保留原生 DECODE，PackLoop packed 使用相同的确定性算术。

每格为 **整批端到端 tok/s / 端到端加速 / 仅解码加速**。先对各输入组的重复耗时取中位数，再按各组总时间聚合；倍率分母是对应方法/数据集实际配对的共享 AR，不使用一个统一的常数。

| 方法 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| WaveFront | 112.9 / 2.75× / 2.79× | 111.7 / 2.73× / 2.78× | 118.1 / 2.88× / 2.94× |
| LoopSpec single | 112.8 / 2.75× / 2.79× | 111.3 / 2.72× / 2.77× | 118.4 / 2.90× / 2.95× |
| LoopSpec dual | 126.3 / 3.08× / 3.14× | 120.4 / 2.96× / 3.02× | 128.2 / 3.14× / 3.21× |
| CopyLoop | 133.2 / 3.24× / 3.31× | 136.6 / 3.36× / 3.44× | 177.6 / 4.38× / 4.52× |
| LoopCache M1 | 125.8 / 3.06× / 3.12× | 119.5 / 2.94× / 2.99× | 127.0 / 3.11× / 3.17× |
| LoopCache M2 | 64.4 / 1.57× / 1.58× | 62.6 / 1.54× / 1.55× | 62.9 / 1.54× / 1.55× |
| LoopCache M3 | 74.0 / 1.80× / 1.81× | 71.3 / 1.74× / 1.76× | 72.5 / 1.79× / 1.80× |
| LoopFill | 142.9 / 3.47× / 3.56× | 144.2 / 3.54× / 3.63× | 173.4 / 4.26× / 4.39× |
| PackLoop packed | 147.0 / 3.58× / 3.67× | 145.3 / 3.56× / 3.65× | 196.4 / 4.82× / 5.00× |

PackLoop 的点估计在本档位最高。该结果不能外推到 PackLoop 论文负载网格；LoopFill 的 local-only、FP16、greedy 结果也不复验论文的 BF16/L20X 或 SpecBench 采样设置。`unified-decode` 在另一张物理卡单独计时，不能把两张表相减当作 attention 内核消融。

## 审计与追溯

[机器可读汇总](native_ouro14_historical_b4_summary.json)含吞吐、TTFT、TPOT、峰值显存和按输入组重抽样的 95% 区间。执行记录的 `setup.git_commit` 是 `02583e9c784cb7810b5ae15845990c9e7f05fece`；覆盖审计所用执行指纹是 `ec8e0c759243fe5aec7a962610db3470069fc516033511ef622c61636d57d404`。审计结论为 `native-packloop` **1/84** 档，并未验收其余档位。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `92e1b3652d1d6a10c9b6a6a518a97c101cba965c9dd5ae3b7b217c191e8b71da` |
| 原始配对计时 | `73a3edff353dc373c6634c23f254efd27fca62316dd3b0d7f450350a08eeb015` |
| 机器可读汇总 | `3816b641849fed95f782593beb7c94a9a254c223c5bb142675231423bb26e8d8` |
| 单档覆盖审计 | `3a61a06c468a5145957b57a7371d4a0e0ecc8f496798df841f2d46388ff7a92d` |

正确性和计时来自集群 `/gx/LoopSpec_bench_ar_preflight.vJiKO4AP/repo/results/` 下的 `native_ouro14_historical_b4_correctness.RjuPKvZT/result.json` 和 `native_ouro14_historical_b4_timing.5SdYW0AN/result.json`。汇总与覆盖审计在 `/gx/LoopSpec_bench_main_06dd2c6.M8txiQOK/repo/results/native_ouro14_b4_audit.7OAuQY3K/`。
