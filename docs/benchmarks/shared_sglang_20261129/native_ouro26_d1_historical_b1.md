# A800 原生 DECODE：Ouro-2.6B 深度 1、历史 B=1

2026-11-30，A800 GPU 4（`GPU-deacbfb9-4b41-7164-082e-5cf5961071d8`），Ouro-2.6B FP16，目标深度 4。GSM8K、MATH-500、HumanEval 各 5 题，每题固定生成 128 个 greedy token，每个方法同卡配对重复 5 次。使用矩形 KV 池，不共享 prompt KV。

各方法配对的共享全深度 AR 端到端吞吐为 5.23–5.32 tok/s。冻结 HF AR 仅验证 token。全部 **675/675** 个计时配对通过双 AR 和实际 forward 批大小验收。

每格为 **端到端 tok/s / 端到端加速 / 仅解码加速**。每题先取重复耗时中位数，再按数据集聚合。

| 方法 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| WaveFront | 16.20 / 3.09× / 3.15× | 16.19 / 3.05× / 3.11× | 17.08 / 3.23× / 3.30× |
| LoopSpec single | 16.22 / 3.09× / 3.15× | 16.25 / 3.07× / 3.13× | 16.94 / 3.22× / 3.29× |
| LoopSpec dual | 17.53 / 3.34× / 3.42× | 17.48 / 3.29× / 3.36× | 17.84 / 3.40× / 3.48× |
| CopyLoop | 21.36 / 4.08× / 4.20× | 23.57 / 4.44× / 4.58× | 38.14 / 7.23× / 7.68× |
| LoopCache M1 | 17.40 / 3.33× / 3.40× | 17.49 / 3.31× / 3.38× | 17.53 / 3.34× / 3.41× |
| LoopCache M2 | 9.56 / 1.82× / 1.83× | 9.21 / 1.74× / 1.75× | 9.21 / 1.75× / 1.76× |
| LoopCache M3 | 10.19 / 1.93× / 1.95× | 10.13 / 1.91× / 1.93× | 10.09 / 1.92× / 1.94× |
| LoopFill | 24.53 / 4.68× / 4.84× | 25.78 / 4.86× / 5.05× | 35.06 / 6.67× / 7.04× |
| PackLoop | 23.29 / 4.43× / 4.58× | 25.54 / 4.82× / 4.99× | 40.95 / 7.78× / 8.31× |

端到端点估计中，LoopFill 在 GSM8K 和 MATH-500 最高，PackLoop 在 HumanEval 最高。每个数据集只有五道独立历史题；不据此判定统计显著性，也不把这些结果推广到独立异题并发、连续组批或论文负载。

## 审计与追溯

[机器可读汇总](native_ouro26_d1_historical_b1_summary.json)另含 TTFT、TPOT、峰值显存与区间。独立重算与集群生成的汇总逐字节相同。执行提交为 `b007e989bd480a7cb5d68ce68ac4b135cfa3aad5`，执行指纹 `c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8`。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `ea36a0f949b90551a11a615ca84c27acb007c21e6c4a4cd3b088943d48df2966` |
| 原始配对计时（gzip） | `8c28256814a04469b2b74e410ee78ee68905707b5fa8234794a76ec775b2b48c` |
| 机器可读汇总 | `8e4861fcf9290de3d31a519820aa0726a1a119ba773b0557d21366d8dcf0e67e` |
| 三档联合覆盖审计 | `8147e5cf4e232b68552be6702f468a527ded8702d2e71ed754f072d62a9c4ffa` |

原始记录在 `/gx/LoopSpec_bench_main_b007e98.LK74kSKW/repo/results/ouro26_native_historical_b1.2LTXYfjw/cell/`，联合覆盖审计在 `/gx/LoopSpec_bench_main_5140f6d.drtIWCfH/repo/native_matrix_audit.CRCrS81q/audit.json`。
