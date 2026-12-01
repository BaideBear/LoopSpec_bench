# A800 原生 DECODE：Ouro-2.6B 深度 1、历史 B=16

2026-12-02（北京时间）完成。单张 A800 GPU 4（`GPU-deacbfb9-4b41-7164-082e-5cf5961071d8`），Ouro-2.6B FP16，目标深度 4。GSM8K、MATH-500、HumanEval 各 5 道历史题，每组 16 个同题请求，每请求固定生成 128 个 greedy token，五次交替同卡配对。矩形 KV 池，不共享 prompt KV。

**675/675** 对同时匹配共享 SGLang AR 和冻结 HF AR。组批复验显示，两臂计时中的每次循环 forward 都有 16 条外部请求参与。所有倍率以同卡、同组、全深度 SGLang AR 为分母，HF 不参与计时。

| 方法 | 三数据集端到端 tok/s | 端到端加速 | 仅解码加速 |
| --- | ---: | ---: | ---: |
| WaveFront | 243.29 | 3.00× | 3.08× |
| LoopSpec single | 243.32 | 3.01× | 3.08× |
| LoopSpec dual | 259.50 | 3.20× | 3.29× |
| CopyLoop | 358.06 | 4.41× | 4.61× |
| LoopCache M1 | 257.84 | 3.18× | 3.27× |
| LoopCache M2 | 137.82 | 1.70× | 1.71× |
| LoopCache M3 | 143.44 | 1.77× | 1.79× |
| LoopFill | 309.24 | 3.82× | 3.96× |
| PackLoop | 348.26 | 4.29× | 4.47× |

各方法配对的 AR 端到端吞吐为 80.94–81.20 tok/s。每组先取两臂各自五次耗时的中位数，再汇总 15 组耗时求比。27 个「方法 × 数据集」组合的端到端配对耗时比中，去趋势后的计时顺序效应中位数绝对值最大为 1.71%；未用该诊断校正倍率。此固定批历史结果不用于验收 LoopFill 的 sampled SpecBench 或 PackLoop 的 BF16 连续 GSM8K。

## 审计与追溯

[机器可读汇总](native_ouro26_d1_historical_b16_summary.json)包含逐数据集吞吐、TTFT、TPOT、峰值显存和配对重抽样区间。终态审计确认此前 630 对未发生变化，新增 45 对均严格通过。执行提交 `b007e989bd480a7cb5d68ce68ac4b135cfa3aad5`，执行指纹 `c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8`。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `eadd4e8b55e0a757164e40195360b9d7cb447f406610844bbdb1fdd79fe9155d` |
| 原始配对计时 | `c24c45c869bb5f419b9456eb5bf8ac27c8bf7236e3c4ef1f18ccd7dcd0959404` |
| 终态运行收据 | `18ad6972c26624ba6b8a3b2b29838a7c9dbd3d6891c63ba39ce393dcb7b30b46` |
| 机器可读汇总 | `d4b0fb37a6721f093e4dd744441bbff844300d0471c4fc6f469a2b04644a1453` |
| 终态封存与 13 档联合覆盖 | `1174bb229dcbbc75f98a81a88b2bc306ac07e5e30eec771b5302e7ab599d7353` |
| 组批审计 | `ab8d8764418d973ccbde464787ad0a7e5a85afc643375d52c03c3a371db79156` |
| 配对顺序诊断 | `956cb9d147cce7c1ad2b238efccd4d4a999847010477ec78aacc61dec146f0f9` |

原始记录在 `/gx/LoopSpec_bench_main_b007e98.LK74kSKW/repo/ouro26_historical_d1_b16_queue.wK8Tawoe/cell/`。审计和 CSV 在 `/gx/LoopSpec_bench_main_0388ec0.2AtGwXiS/ready/ouro26-d1-b16-terminal.W494KrXw/`。
