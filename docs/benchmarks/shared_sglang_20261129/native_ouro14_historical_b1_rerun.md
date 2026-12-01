# A800 原生 DECODE：Ouro-1.4B 历史 B=1 复测

2026-12-01，A800 GPU 5（`GPU-608770c1-ce99-323c-07a5-ab197153dd32`），Ouro-1.4B FP16，目标深度 4，草稿档位 1。GSM8K、MATH-500、HumanEval 各 5 道历史题，每题生成 128 个 greedy token、重复 5 次，方法与 AR 的计时顺序交替。

**675/675 对严格通过。** 每个方法都与同卡、同输入、同配置的 SGLang 全深度 AR 配对。HF 只用于独立 token 校验，不参与计时。PackLoop 的 packed/split 均参与正确性检查，表中计时使用 packed。

每组先取重复耗时的中位数，再分别汇总方法和 AR 的时间求倍率。下表为三数据集合计，不平均各数据集倍率。

| 方法 | 端到端加速 | 仅解码加速 |
| --- | ---: | ---: |
| WaveFront | 2.819× | 2.868× |
| LoopSpec single | 2.815× | 2.863× |
| LoopSpec dual | 3.104× | 3.166× |
| CopyLoop | 3.722× | 3.819× |
| LoopCache M1 | 3.059× | 3.119× |
| LoopCache M2 | 1.559× | 1.567× |
| LoopCache M3 | 1.807× | 1.821× |
| LoopFill | 4.113× | 4.236× |
| PackLoop packed | 4.017× | 4.132× |

[按数据集的机器可读汇总](native_ouro14_historical_b1_rerun_summary.json)另含吞吐、TTFT、TPOT、峰值显存和按输入组重抽样的区间。[各 batch 折线图](native_ouro14_d1_batch_speedup_rerun.png)的实心点为本轮 `B=1/64`，空心点为旧执行指纹的 `B=2/4/8/16/32`；不同执行指纹不连线，[CSV](native_ouro14_d1_batch_speedup_rerun.csv)逐行标记 `current` 或 `archived`。这是固定 batch、FP16、greedy 历史面板，不能作为 LoopFill 或 PackLoop 的论文协议复现倍率。

## 审计与追溯

原执行提交为 `b007e989bd480a7cb5d68ce68ac4b135cfa3aad5`，执行源码指纹为 `c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8`。审计逐对核对先前已封存的 630 对，确认未改写，终态追加的 45 对全部严格通过。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `936435c47571e135189c3e0b3aeacf504a906821c210850bebb7daf2b7b396eb` |
| 原始配对计时（gzip） | `373307a603ffdfbe7d8ce087c56518f9985a25c9512d51b919c076f8b1bb5498` |
| 按数据集汇总 | `dbe976e326e197f4256449f02487ece4e792a99b7d2fa3fbe0580ba77d8a6073` |
| 统一矩阵覆盖审计 | `0cb46892f77c67998d779e4408b17eeac01ccb228755f46de6207aa032d34e64` |
| 正式矩阵加速比 CSV | `8fa9dd79b67596e58d02803d01b8792d08ab9c26cc9743d0dd6258405034a2c8` |

封存目录：`/gx/LoopSpec_bench_main_ac61d25.aSFBSUAw/ready/live-coverage.97aGboNJ/sealed/`。正文保留[旧执行指纹原始报告](native_ouro14_historical_b1.md)，两次结果不拼成同一档的重复测量。
