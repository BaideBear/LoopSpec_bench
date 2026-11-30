# A800 原生 DECODE：Ouro-1.4B 历史 B=64

2026-11-30，A800 GPU 6（`GPU-8c80a093-8254-7eb4-db21-6a1bbe2d5d83`），Ouro-1.4B FP16、目标深度 4、矩阵草稿档位 1。GSM8K、MATH-500、HumanEval 各 5 组，每组含 64 个同题独立请求，每请求固定生成 128 个 greedy token，每组重复 5 次。矩形 KV 池不共享 prompt KV。

各方法配对的同卡共享全深度 AR 端到端总吞吐为 525.6–569.8 tok/s。独立 HF AR 只校验 token，不参与计时。全部 **675/675** 个计时配对通过双 AR 与真实 `B=64` forward 验收。PackLoop 的 packed 和 split 都通过正确性验收，正式计时只报告选中的 packed 路径。

每格为 **整批端到端 tok/s / 端到端加速 / 仅解码加速**。每组先取重复耗时中位数，再按数据集聚合。

| 方法 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| WaveFront | 1214.3 / 2.14× / 2.19× | 1007.6 / 1.90× / 1.98× | 1164.1 / 2.12× / 2.20× |
| LoopSpec single | 1239.6 / 2.19× / 2.25× | 1019.0 / 1.93× / 2.01× | 1169.3 / 2.14× / 2.22× |
| LoopSpec dual | 1310.9 / 2.30× / 2.37× | 1041.6 / 1.98× / 2.06× | 1221.5 / 2.23× / 2.32× |
| CopyLoop | 1013.0 / 1.78× / 1.82× | 816.6 / 1.55× / 1.59× | 1125.0 / 2.06× / 2.13× |
| LoopCache M1 | 1352.5 / 2.38× / 2.46× | 1105.4 / 2.09× / 2.19× | 1232.3 / 2.26× / 2.36× |
| LoopCache M2 | 739.7 / 1.31× / 1.32× | 619.8 / 1.16× / 1.17× | 689.0 / 1.25× / 1.27× |
| LoopCache M3 | 657.6 / 1.17× / 1.17× | 552.1 / 1.04× / 1.04× | 615.3 / 1.12× / 1.12× |
| LoopFill | 608.1 / 1.08× / 1.08× | 529.6 / 1.00× / 1.00× | 652.6 / 1.19× / 1.20× |
| PackLoop packed | 1317.5 / 2.33× / 2.40× | 1018.5 / 1.93× / 2.00× | 1386.3 / 2.53× / 2.65× |

端到端吞吐点估计中，LoopCache M1 在 GSM8K 和 MATH-500 最高，PackLoop packed 在 HumanEval 最高。LoopFill 在 MATH-500 的端到端倍率约为 `0.996×`，表中四舍五入为 `1.00×`；按题目配对重抽样的 95% 区间为 `0.79–1.24×`。每个数据集只有五个独立题目，同题副本不算独立样本，不以此作显著性判定，也不以此替代独立异题并发或论文负载。

## 审计与追溯

[机器可读汇总](native_ouro14_historical_b64_summary.json)另含 TTFT、TPOT、峰值显存与区间。独立重算的汇总与集群生成的汇总逐字节相同。执行提交为 `b007e989bd480a7cb5d68ce68ac4b135cfa3aad5`，覆盖审计的执行指纹为 `c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8`。该指纹下目前验收 **1/84** 档；旧版 `B=1/2/4/8/16/32` 不计入本指纹的覆盖。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `7fcdc188b92dc54ae80acd6e2ce7f09a3024d6fdaed417bc017e4630aa4359ef` |
| 原始配对计时（gzip） | `8b94613d6a1a24cc2ba1e4ed3702b5cd28b0fdda82695175c9c60d1dd93922c6` |
| 机器可读汇总 | `28696a7bd1ff7546fbf64d0c32c3af639f397ae9c1889ec84e6a752c1333ade7` |
| 覆盖审计 | `7095a84422a296a16da75f6467d56a9afd393239309c26da18e6cafa48e7c5a3` |

原始记录在 `/gx/LoopSpec_bench_main_b007e98.LK74kSKW/repo/results/native_ouro14_historical_b64.7MwUaoTw/`，覆盖审计在 `/gx/LoopSpec_bench_a800_kv_audit.BBqF87tn/repo/results/native_matrix_audit.4dzsZZ4e/coverage.json`。
