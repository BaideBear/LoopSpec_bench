# A800 原生 DECODE：Ouro-1.4B 历史 B=4 复测

2026-12-02，A800 GPU 5（`GPU-608770c1-ce99-323c-07a5-ab197153dd32`），Ouro-1.4B FP16，目标深度 4，草稿档位 1。GSM8K、MATH-500、HumanEval 各 5 道历史题，每请求生成 128 个 greedy token；每组 5 次重复，方法与 AR 的计时顺序交替。

**675/675 对严格通过。** 九种方法均在同卡、同输入、同配置下与 SGLang 全深度 AR 配对，并匹配独立 HF token 参考；HF 不参与计时。运行计数独立复核显示，九种方法和共享 AR 的每次循环前向均包含 4 条请求。该计数指外部请求数，不是候选位置数。

每组先取重复耗时的中位数，再分别汇总方法和 AR 的时间求倍率，不平均各数据集倍率。

| 方法 | 端到端加速 | 仅解码加速 |
| --- | ---: | ---: |
| WaveFront | 2.790× | 2.838× |
| LoopSpec single | 2.784× | 2.831× |
| LoopSpec dual | 3.060× | 3.120× |
| CopyLoop | 3.589× | 3.678× |
| LoopCache M1 | 3.030× | 3.089× |
| LoopCache M2 | 1.551× | 1.559× |
| LoopCache M3 | 1.771× | 1.784× |
| LoopFill | 3.735× | 3.834× |
| PackLoop packed | 3.918× | 4.028× |

[按数据集的机器可读汇总](native_ouro14_historical_b4_rerun_summary.json)含吞吐、TTFT、TPOT、峰值显存及区间。[各批次折线图](native_ouro14_d1_batch_speedup_rerun.png)和[图表数据](native_ouro14_d1_batch_speedup_rerun.csv)区分本轮验收档与旧指纹的对照结果。此固定批、FP16、greedy 实验不是 LoopFill 或 PackLoop 的论文协议复测。[旧执行指纹的 B=4 报告](native_ouro14_historical_b4.md)保留，不与本档拼接。

## 审计与追溯

原执行提交为 `b007e989bd480a7cb5d68ce68ac4b135cfa3aad5`，执行源码指纹为 `c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8`。最终回执保留先前封存的 630 对，新增 45 对均严格通过。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `c2df5bca2b169d3f2452e0296f402c3893bc01f15cb4daf374dc45e645397761` |
| 原始配对计时（gzip） | `d243c62c6818c234af08fda45aa40b795bc4980db51f216a043d7e164725aab9` |
| 终态回执 | `2ee23130ff7e24498c94c030196da44546efb2986908f39107af27c68b87e58e` |
| 按数据集汇总 | `c4f23635d01d1ecfd28d043d60cf5ebfd010ad378f255105b2fcb5b4b8940808` |
| 组批计数审计 | `5c9f2b9897bb0252f224d2feaab6f141b38bc6d231edb4f71af8e4b01029395f` |
| 统一矩阵覆盖审计 | `c202d9d7b70f03d7039e4d9c5f0e50b18ad7f8f24490ca062e9f5dce8b891fbc` |
| 正式矩阵加速比 CSV | `3e77cac4b14578971748fe6f9e905e9b5124b7b1620a395ee8621ec342fb822d` |

集群封存目录：`/gx/LoopSpec_bench_main_64dfe65.4q4axLlP/ready/ouro14-d1-b4-certified.88d2m5Ci/`。
