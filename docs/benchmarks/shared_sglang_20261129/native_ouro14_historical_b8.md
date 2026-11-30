# A800 原生 DECODE：Ouro-1.4B 历史 B=8

2026-11-30，A800 GPU 5（`GPU-608770c1-ce99-323c-07a5-ab197153dd32`），Ouro-1.4B FP16、目标深度 4、矩阵草稿档位 1。三个数据集各 5 组历史题，每组由同题的 8 个独立请求组成；每条固定生成 128 个 greedy token，每组重复 5 次。

同物理 GPU 上与每种方法交替计时的共享全深度 AR，端到端吞吐为 78.7–80.7 tok/s。独立 HF AR 只用于正确性校验。全部 **675/675** 个计时配对均通过双 AR 和真实 `B=8` 校验。PackLoop packed 与 split 均核验正确性，仅发布 packed 的计时。

每格为 **整批端到端 tok/s / 端到端加速 / 仅解码加速**。每组先对重复耗时取中位数，再用该组集的 AR 总时间除以方法总时间。

| 方法 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| WaveFront | 216.2 / 2.72× / 2.76× | 214.0 / 2.67× / 2.72× | 228.6 / 2.86× / 2.91× |
| LoopSpec single | 215.5 / 2.72× / 2.77× | 214.9 / 2.68× / 2.73× | 228.1 / 2.83× / 2.88× |
| LoopSpec dual | 240.4 / 3.03× / 3.09× | 232.7 / 2.91× / 2.97× | 247.4 / 3.07× / 3.13× |
| CopyLoop | 247.3 / 3.11× / 3.18× | 254.5 / 3.17× / 3.25× | 335.8 / 4.19× / 4.31× |
| LoopCache M1 | 238.9 / 3.00× / 3.06× | 229.2 / 2.87× / 2.93× | 245.7 / 3.06× / 3.12× |
| LoopCache M2 | 122.6 / 1.54× / 1.55× | 121.6 / 1.51× / 1.52× | 121.7 / 1.51× / 1.52× |
| LoopCache M3 | 138.1 / 1.74× / 1.75× | 133.9 / 1.66× / 1.68× | 138.3 / 1.72× / 1.73× |
| LoopFill | 247.7 / 3.10× / 3.16× | 249.8 / 3.10× / 3.18× | 299.0 / 3.72× / 3.82× |
| PackLoop packed | 269.0 / 3.42× / 3.49× | 262.2 / 3.27× / 3.36× | 332.2 / 4.15× / 4.28× |

端到端吞吐点估计中，PackLoop 在 GSM8K、MATH-500 最高，CopyLoop 在 HumanEval 最高。与 [B=4](native_ouro14_historical_b4.md) 同属原生矩阵，但两档使用了不同物理卡和各自校准，不能用两档差值隔离 batch 的影响。这个同题副本的 FP16 greedy 结果不验证 LoopFill 或 PackLoop 论文的原始负载和硬件。

## 审计与追溯

[机器可读汇总](native_ouro14_historical_b8_summary.json)含吞吐、TTFT、TPOT、峰值显存和按输入组重抽样的 95% 区间。执行记录的 `setup.git_commit` 是 `dd151b5ba886edea85828fa1487166040c3fa8cf`。`B=4` 与 `B=8` 联合审计核对了同一个执行指纹 `ec8e0c759243fe5aec7a962610db3470069fc516033511ef622c61636d57d404`，覆盖 **2/84** 档。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `9bc115c88c2ceb18c7ef47b150707baa0a64711c2595e15bd0a3dd6d0367907d` |
| 原始配对计时 | `874d21a92c6764b0a1ebdee1c2cec5c1afb3a7577631f27e8452eb9e8230177c` |
| 机器可读汇总 | `b4df2ce1c224ac5cf75c8510beff7ee9dce2ae575d161428748f4a8490bee943` |
| 两档覆盖审计 | `a9802febd0aaac8097603af386d5b821511173fbf05731f7ada705eb5aca2d52` |

原始记录在 `/gx/LoopSpec_bench_main_dd151b5.lOcmgCi2/repo/results/native_ouro14_historical_b8_pipeline.wi3kNiep/`。汇总和覆盖审计在 `/gx/LoopSpec_bench_main_585a431.5Pfe9n2v/repo/results/native_ouro14_b8_audit.iE6wXJGX/`。
