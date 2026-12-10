# A800 原生 DECODE：Ouro-1.4B 历史 B=16

2026-11-30，A800 GPU 6（`GPU-8c80a093-8254-7eb4-db21-6a1bbe2d5d83`），Ouro-1.4B FP16、目标深度 4、矩阵草稿档位 1。GSM8K、MATH-500、HumanEval 各 5 组，每组有 16 个同题独立请求；每条固定生成 128 个 greedy token，每组重复 5 次。

同卡共享全深度 AR 的整批端到端吞吐为 156.0–158.0 tok/s。独立 HF AR 只用于正确性校验。全部 **675/675** 个计时配对通过双 AR 和真实 `B=16` 校验。PackLoop 的 packed 与 split 均通过逐 token 校验，正式计时只发布 packed。

每格为 **整批端到端 tok/s / 端到端加速 / 仅解码加速**。每组先对重复耗时取中位数，再按数据集聚合。

| 方法 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| WaveFront | 415.0 / 2.64× / 2.68× | 399.8 / 2.55× / 2.61× | 429.0 / 2.72× / 2.78× |
| LoopSpec single | 414.4 / 2.64× / 2.68× | 398.9 / 2.55× / 2.61× | 428.7 / 2.72× / 2.78× |
| LoopSpec dual | 460.2 / 2.93× / 2.99× | 430.6 / 2.75× / 2.83× | 458.6 / 2.91× / 2.98× |
| CopyLoop | 454.8 / 2.88× / 2.94× | 446.0 / 2.85× / 2.93× | 590.0 / 3.75× / 3.87× |
| LoopCache M1 | 458.2 / 2.91× / 2.97× | 428.8 / 2.75× / 2.82× | 460.0 / 2.93× / 2.99× |
| LoopCache M2 | 235.1 / 1.50× / 1.51× | 228.2 / 1.46× / 1.47× | 231.2 / 1.47× / 1.48× |
| LoopCache M3 | 253.6 / 1.62× / 1.63× | 240.6 / 1.54× / 1.55× | 249.3 / 1.58× / 1.59× |
| LoopFill | 402.6 / 2.55× / 2.59× | 387.1 / 2.48× / 2.54× | 466.8 / 2.97× / 3.04× |
| PackLoop packed | 505.5 / 3.22× / 3.29× | 471.9 / 3.02× / 3.11× | 606.9 / 3.85× / 3.97× |

PackLoop 在这三个数据集的端到端吞吐点估计均最高。与 [B=4](native_ouro14_historical_b4.md) 和 [B=8](native_ouro14_historical_b8.md) 一样，这是 A800 同题副本的 FP16 greedy 结果，不代表独立异题组，也不验证 LoopFill 或 PackLoop 的论文负载与硬件。三档所在卡与校准表不同，跨档差值不能只归因于 batch。

## 审计与追溯

[机器可读汇总](native_ouro14_historical_b16_summary.json)含吞吐、TTFT、TPOT、峰值显存和按输入组重抽样的 95% 区间。本档原始执行记录的 `setup.git_commit` 是 `ef82d8f0ac770822843792d3112b4f3e96ce8b7f`。联合审计核对了三个已完成档位的同一执行指纹 `ec8e0c759243fe5aec7a962610db3470069fc516033511ef622c61636d57d404`，覆盖 **3/84**。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `8700d4366bb3cb570f84bd8afd928e040c614ab3ec078c9b2f1c60f936778668` |
| 原始配对计时 | `3d29bfa28ea2cc4066a3a80c6858c0161f7d202e260db38b637c07463995f847` |
| 机器可读汇总 | `6c0f2411d553a4799a54fff8a7e9bb9d9c4670ca326163d8bbf3ae5bf0570f12` |
| 覆盖审计 | `2ec42495c17c00a3ed534ec244b4adcdc29829ef5c6e8d4cf25118629434f921` |

原始记录在 `/gx/LoopSpec_bench_main_ef82d8f.HaTwkg/repo/results/native_ouro14_historical_b16_pipeline.hh13WS/`。汇总和覆盖审计在 `/gx/LoopSpec_bench_packloop_layout.GtejeQym/repo/results/native_ouro14_b16_audit.WmcUyLfV/`。
