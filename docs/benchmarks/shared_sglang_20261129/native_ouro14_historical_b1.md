# A800 原生 DECODE：Ouro-1.4B 历史 B=1

2026-11-30，A800 GPU 7（`GPU-f7fcacba-741b-a1ea-b370-4780cd948f6d`），Ouro-1.4B FP16、目标深度 4、矩阵草稿档位 1。GSM8K、MATH-500、HumanEval 各 5 道历史题；每请求固定生成 128 个 greedy token，每组重复 5 次。

同卡共享全深度 AR 的端到端吞吐为 10.28–10.40 tok/s。独立 HF AR 只用于正确性校验。全部 **675/675** 个计时配对通过双 AR 校验。PackLoop 的 packed 和 split 都通过逐 token 检查，正式计时只发布 packed。

每格为 **端到端 tok/s / 端到端加速 / 仅解码加速**。每组先对重复耗时取中位数，再按数据集聚合。

| 方法 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| WaveFront | 28.5 / 2.77× / 2.81× | 28.6 / 2.77× / 2.81× | 30.2 / 2.93× / 2.98× |
| LoopSpec single | 28.6 / 2.78× / 2.82× | 28.6 / 2.76× / 2.81× | 30.3 / 2.93× / 2.98× |
| LoopSpec dual | 32.1 / 3.12× / 3.18× | 31.4 / 3.03× / 3.09× | 32.8 / 3.16× / 3.23× |
| CopyLoop | 34.2 / 3.33× / 3.40× | 36.5 / 3.51× / 3.60× | 46.6 / 4.50× / 4.65× |
| LoopCache M1 | 31.6 / 3.08× / 3.14× | 30.8 / 2.97× / 3.02× | 32.5 / 3.14× / 3.20× |
| LoopCache M2 | 16.2 / 1.58× / 1.58× | 16.1 / 1.55× / 1.56× | 16.0 / 1.55× / 1.55× |
| LoopCache M3 | 18.9 / 1.83× / 1.85× | 18.6 / 1.79× / 1.80× | 18.8 / 1.83× / 1.84× |
| LoopFill | 39.2 / 3.80× / 3.90× | 40.9 / 3.93× / 4.04× | 49.2 / 4.78× / 4.95× |
| PackLoop packed | 37.7 / 3.65× / 3.75× | 38.3 / 3.69× / 3.78× | 51.2 / 4.96× / 5.15× |

端到端吞吐点估计中，LoopFill 在 GSM8K 和 MATH-500 最高，PackLoop 在 HumanEval 最高。这是单请求、FP16、greedy 历史面板，不是独立异题面板或闭源算法的论文吞吐复验。

## 审计与追溯

[机器可读汇总](native_ouro14_historical_b1_summary.json)含吞吐、TTFT、TPOT、峰值显存和按输入组重抽样的 95% 区间。原始执行的 `setup.git_commit` 为 `ef82d8f0ac770822843792d3112b4f3e96ce8b7f`。联合审计核对了 `B=1/4/8/16` 的同一执行指纹 `ec8e0c759243fe5aec7a962610db3470069fc516033511ef622c61636d57d404`；四档共 2700/2700 个配对通过。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `138bcb3763fc44a6eaf10f9bb6ba6ef1970eefee87a58482ecbdfbea7b01b95e` |
| 原始配对计时 | `2c928d61d982c5f6dafe6cd785f6f13cd410325d60bb4e9af8c3596ce8f052bb` |
| 机器可读汇总 | `36b30a42cfae1a5c0110f4e663aeca7b689f51e1b4492a242f3629e4e55e6e2e` |
| 覆盖审计 | `a2e4ee6a300a18ea7a1eb7a2ffc0edbccf763ed0f15f9637e63c3f2cbf98aaee` |

原始记录位于 `/gx/LoopSpec_bench_native_b1_ef82d8f.5brMSqFR/repo/results/native_ouro14_historical_b1/`，汇总和审计位于 `/gx/LoopSpec_bench_main_1ede596.HyAXw8UW/repo/results/native_ouro14_b1_audit.b1RArHXe/`。
