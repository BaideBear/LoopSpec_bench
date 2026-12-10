# A800 原生 DECODE：Ouro-1.4B 深度 2、历史 B=4

2026-12-01 完成。单张 A800 GPU 7（`GPU-f7fcacba-741b-a1ea-b370-4780cd948f6d`），Ouro-1.4B FP16，目标深度 4。GSM8K、MATH-500、HumanEval 各 5 道历史题，每组 4 个同题请求，每请求固定生成 128 个 greedy token，五次交替同卡配对。矩形 KV 池，不共享 prompt KV。

**675/675** 对同时匹配共享 SGLang AR 和冻结 HF AR。组批计数复验确认每次循环 forward 都有 4 条请求参与。所有速度以同卡、同组、全深度的 SGLang AR 为分母；HF 不参与计时。

| 方法 | 三数据集端到端 tok/s | 端到端加速 | 仅解码加速 |
| --- | ---: | ---: | ---: |
| WaveFront | 75.11 | 1.83× | 1.85× |
| LoopSpec single | 75.02 | 1.83× | 1.85× |
| LoopSpec dual | 125.43 | 3.06× | 3.12× |
| CopyLoop | 107.42 | 2.61× | 2.66× |
| LoopCache M1 | 75.01 | 1.83× | 1.84× |
| LoopCache M2 | 53.68 | 1.31× | 1.31× |
| LoopCache M3 | 60.05 | 1.46× | 1.47× |
| LoopFill | 152.89 | 3.72× | 3.82× |
| PackLoop | 105.55 | 2.57× | 2.61× |

各方法配对的 AR 吞吐约 41 tok/s。每题先求两臂各自五次耗时的中位数，再汇总 15 题的耗时求比。LoopFill 在三数据集的端到端点估计均最高；此处是固定批、greedy、同题副本，不能作为 LoopFill 的 SpecBench 论文倍率。与历史 `B=1/2` 的执行源码指纹一致，但 `B=4` 在不同物理卡运行，每个点均使用自己的同卡 AR。

## 审计与追溯

[机器可读汇总](native_ouro14_d2_historical_b4_summary.json)包含逐数据集吞吐、TTFT、TPOT、峰值显存和配对重抽样区间。执行提交 `b007e989bd480a7cb5d68ce68ac4b135cfa3aad5`，执行指纹 `c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8`。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `0ce2a5fe47178ab2f7393d5748289820211756e64711b9487f80a692355b0729` |
| 原始配对计时 | `33fd531b99d03102433edc95f0f494985b70bba47541f3b6ea5cd2f287b2c18d` |
| 机器可读汇总 | `731c8f30df49dc57dd25ab1694487aa367a8d68c02925a1594a7806c9661227e` |
| 八档联合覆盖审计 | `ed1389ff46e7a5f01b836c2d7169c680f71f5a0e766d1e49a772f279d9f8873a` |
| 八档组批审计 | `6ee5a89fba11e2186a84e3a8d9f469627a20255f5a90bdd4808a9d6da44bfae0` |

原始记录在 `/gx/LoopSpec_bench_main_b007e98.LK74kSKW/repo/next_native_cells.42vtxw9n/ouro-1.4b-d2-b4/cell/`。两项联合审计均在 `/gx/LoopSpec_bench_main_2cd3ef1.DVR3JqpE/ready/results/ouro14-d2-b4-certified.GfXNlhCS/`。
