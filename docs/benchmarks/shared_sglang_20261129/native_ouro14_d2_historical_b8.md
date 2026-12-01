# A800 原生 DECODE：Ouro-1.4B 深度 2、历史 B=8

2026-12-01 完成。单张 A800 GPU 7（`GPU-f7fcacba-741b-a1ea-b370-4780cd948f6d`），Ouro-1.4B FP16，目标深度 4。GSM8K、MATH-500、HumanEval 各 5 道历史题，每组 8 个同题请求，每请求固定生成 128 个 greedy token，五次交替同卡配对。矩形 KV 池，不共享 prompt KV。

**675/675** 对同时匹配共享 SGLang AR 和冻结 HF AR。组批计数复验确认，在两臂测得的每个循环 forward 中都有 8 条请求参与。所有倍率以同卡、同组、全深度 SGLang AR 为分母；HF 不参与计时。

| 方法 | 三数据集端到端 tok/s | 端到端加速 | 仅解码加速 |
| --- | ---: | ---: | ---: |
| WaveFront | 146.85 | 1.82× | 1.83× |
| LoopSpec single | 146.48 | 1.82× | 1.83× |
| LoopSpec dual | 242.36 | 3.00× | 3.06× |
| CopyLoop | 205.71 | 2.55× | 2.59× |
| LoopCache M1 | 147.26 | 1.82× | 1.84× |
| LoopCache M2 | 105.10 | 1.30× | 1.30× |
| LoopCache M3 | 115.32 | 1.43× | 1.44× |
| LoopFill | 264.88 | 3.29× | 3.37× |
| PackLoop | 202.38 | 2.51× | 2.55× |

各方法配对的 AR 端到端吞吐为 80.51–80.82 tok/s。每组先取两臂各自五次耗时的中位数，再汇总 15 组耗时求比。这是固定批、同题副本、greedy 的历史面板，不是 LoopFill 的 sampled SpecBench 或 PackLoop 的连续到达论文实验。

## 审计与追溯

[机器可读汇总](native_ouro14_d2_historical_b8_summary.json)包含逐数据集吞吐、TTFT、TPOT、峰值显存和配对重抽样区间。执行提交 `b007e989bd480a7cb5d68ce68ac4b135cfa3aad5`，执行指纹 `c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8`。

| 产物 | SHA-256 |
| --- | --- |
| 正确性证明 | `49d0a64e48bcebfa1dddddbc57eb2a4c4643befd346d78e851242ebfcbc8fd4d` |
| 原始配对计时 | `396386b5c6b2efd8ba94078c5466da33310823cd847026e3eea48128f0eae333` |
| 终态运行收据 | `87bb20bc869c985a65e6aaa4f20c0485e13b3f3d2c0cd37029c82d8f9c7dfb8e` |
| 机器可读汇总 | `f05ef33f4940afd87c8df4f3ec68b845ba305c607fb9a9c06349f2058050d793` |
| 终态封存与 630 个旧配对的前缀审计 | `530cc8616f9a1bccc30845684ec43bc5e39c0915de465fba9d1590a4d26754b4` |
| 组批审计 | `c62fb78d92c2fb1100296d32aa8117ef296cbc5ca8d8eaae759bc92e43bc89f4` |
| 12 档联合覆盖审计 | `3070275055f44482369f6a62eab8c00412cca6fcdb6dae1fa11344b5cd1b7cae` |

原始记录在 `/gx/LoopSpec_bench_main_b007e98.LK74kSKW/repo/results/shared_a800_followup.mCncSmcr/gpu7/ouro-1.4b-historical-d2-b8/`。终态、组批与联合覆盖审计在 `/gx/LoopSpec_bench_main_1ae259d.vFgfCxoV/ready/ouro14-d2-b8-certified.iRUqGQHn/`。
