# A800 unified-decode 对照：Ouro-1.4B 历史 B=4

2026-11-30，A800 GPU 7（`GPU-f7fcacba-741b-a1ea-b370-4780cd948f6d`），Ouro-1.4B FP16、目标深度 4、矩阵草稿档位 1。三个数据集各 5 组历史输入；每组有 4 个独立请求，使用同一道题的副本。每个请求固定生成 128 个 greedy token，每组重复 5 次。所有方法在同一进程、同一物理 GPU 上与共享全深度 AR 交替计时；独立 HF AR 只验证 token，不作为性能分母。

预先完成正确性验证，计时阶段再次验证两臂都真实推进了完整批次，且都与独立 HF AR 逐 token 一致；675/675 对通过。下表每格为端到端 / decode-only 相对共享 AR 的倍率。每组先取重复中位数，倍率为组间 AR 总时间除以策略总时间。原始汇总另有按组重抽样的区间、TTFT、TPOT、吞吐和峰值显存。

| 方法 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| WaveFront | 2.76 / 2.80 | 2.73 / 2.78 | 2.91 / 2.96 |
| LoopSpec single | 2.76 / 2.81 | 2.74 / 2.79 | 2.91 / 2.96 |
| LoopSpec dual | 3.09 / 3.15 | 2.98 / 3.04 | 3.13 / 3.19 |
| CopyLoop | 3.25 / 3.32 | 3.35 / 3.44 | 4.35 / 4.49 |
| LoopCache M1 | 3.07 / 3.13 | 2.93 / 2.99 | 3.10 / 3.17 |
| LoopCache M2 | 1.58 / 1.59 | 1.55 / 1.56 | 1.55 / 1.56 |
| LoopCache M3 | 1.80 / 1.81 | 1.75 / 1.76 | 1.80 / 1.82 |
| LoopFill | 3.45 / 3.53 | 3.49 / 3.58 | 4.24 / 4.38 |
| PackLoop packed | 3.17 / 3.23 | 3.17 / 3.24 | 4.31 / 4.45 |

审计为 **unified-decode 1/84**，不是原生 DECODE 矩阵进度。LoopFill 使用 local-only 历史；这些历史短输入不是论文的 BF16/L20X 测评，也不验证在线 SpecBench 的采样吞吐。PackLoop 的阈值和校准来自这张卡、这个 attention 配置；同样不能作为原论文负载网格的复验。

集群快照：`/gx/LoopSpec_bench_main_6338a0d.EBhLHRMq/repo/results/unified_ouro14_b4_verified.ml8AmM0K/`。该目录归档旧执行源码生成的产物，不能从归档所在快照名推断计时源码；`setup.git_commit` 为 `362b320cc0f33e9429545351f840e282249ce793`，并记录逐文件执行指纹。

| 文件 | SHA-256 |
| --- | --- |
| `correctness.json` | `734305c9d9a26aec200a89ea38009b7547226f32f3bf47d0c8a6b04c05c73795` |
| `timing.json` | `72b04c372fe4c48e25286753ecb2ab3c724093f496d89eed0c917eef9c3de263` |
| `summary.json` | `ceb1cdc4ff3048ad4368283bfb69d00c2ccc27805a73b3e0e35252768300f79b` |
| `coverage.json` | `fb055bc8a198d277686e713858661e11e1264a97b20944bd9bd4cecbf2b0de5e` |
