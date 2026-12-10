# A800 原生 DECODE：Ouro-1.4B 深度 2、历史 B=1

2026-11-30，A800 GPU 5（`GPU-608770c1-ce99-323c-07a5-ab197153dd32`），Ouro-1.4B FP16，目标深度 4。GSM8K、MATH-500、HumanEval 各 5 题，每题固定生成 128 个 greedy token，每组重复 5 次。矩形 KV 池，不共享 prompt KV。

各方法配对的同卡共享全深度 AR 端到端吞吐为 10.28–10.35 tok/s。冻结 HF AR 仅验证 token。全部 **675/675** 个计时配对通过双 AR 和实际 forward 批大小验收。

每格为 **端到端 tok/s / 端到端加速 / 仅解码加速**。每题先取重复耗时中位数，再按数据集聚合。

| 方法 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| WaveFront | 19.02 / 1.85× / 1.86× | 18.65 / 1.81× / 1.83× | 18.97 / 1.84× / 1.85× |
| LoopSpec single | 18.97 / 1.84× / 1.86× | 18.63 / 1.81× / 1.82× | 18.94 / 1.84× / 1.86× |
| LoopSpec dual | 32.15 / 3.12× / 3.19× | 31.24 / 3.03× / 3.09× | 32.78 / 3.17× / 3.23× |
| CopyLoop | 24.63 / 2.39× / 2.42× | 25.79 / 2.50× / 2.53× | 34.17 / 3.31× / 3.38× |
| LoopCache M1 | 18.99 / 1.84× / 1.86× | 18.65 / 1.81× / 1.82× | 19.02 / 1.84× / 1.85× |
| LoopCache M2 | 13.71 / 1.33× / 1.33× | 13.56 / 1.32× / 1.32× | 13.50 / 1.31× / 1.31× |
| LoopCache M3 | 15.58 / 1.52× / 1.52× | 15.07 / 1.46× / 1.47× | 15.50 / 1.50× / 1.51× |
| LoopFill | 39.46 / 3.82× / 3.92× | 40.54 / 3.94× / 4.05× | 49.55 / 4.80× / 4.98× |
| PackLoop | 24.08 / 2.33× / 2.36× | 25.01 / 2.43× / 2.46× | 33.98 / 3.30× / 3.37× |

LoopFill 的三个端到端点估计均最高，但此档只含每数据集五道历史题，不代表异题组批或论文连续负载。

## 审计与追溯

[机器可读汇总](native_ouro14_d2_historical_b1_summary.json)另含 TTFT、TPOT、峰值显存和置信区间。独立重算汇总与集群汇总逐字节相同。执行提交为 `b007e989bd480a7cb5d68ce68ac4b135cfa3aad5`，执行指纹 `c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8`。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `0de089f994419b93a9a9d8596cba9cf85e2a75dd0d66642a87d63e0db58d19e6` |
| 原始配对计时（gzip） | `5f7e289cfb71f038d087e7fd3c8b452acb9bb361f720fd1ae7c4adfad7484c01` |
| 机器可读汇总 | `498e7ca5b8b1303acc8f9b5376c45bb6d608ae6e9a9a8fb1605a03db03489517` |
| 两档联合覆盖审计 | `ac6d67897e507eb47e2b807771e3ba2089eb1370cab292acc429df0c1c8ceef7` |

集群原始记录在 `/gx/LoopSpec_bench_main_b007e98.LK74kSKW/repo/results/ouro14_native_historical_d2_b1.z3cisK5n/cell/`，联合覆盖审计在 `/gx/LoopSpec_bench_main_0f9d65e.ZgV9sxnq/repo/ouro14_native_combined_audit.eqa8MJT8/audit.json`。
