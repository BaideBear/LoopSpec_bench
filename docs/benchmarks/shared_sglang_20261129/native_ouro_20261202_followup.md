# A800 原生 DECODE：Ouro 历史面板复测

2026-12-02 新验收五档。每档 **675/675** 对严格通过，且通过独立组批计数审计。所有倍率均以同一物理 GPU、相同输入和相同配置的 SGLang 全深度 AR 为分母；HF 只负责独立 token 校验。每题 128 个 greedy 输出 token，每组五次交替测量，先取组内中位耗时，再汇总三数据集的两臂耗时求比。

表中每格为 **端到端 / 仅解码** 加速比（×）。

| 方法 | 1.4B 深度 1，B=8 | 1.4B 深度 1，B=16 | 1.4B 深度 2，B=16 | 1.4B 深度 2，B=32 | 2.6B 深度 2，B=4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WaveFront | 2.742 / 2.789 | 2.632 / 2.685 | 1.794 / 1.811 | 1.736 / 1.760 | 1.886 / 1.902 |
| LoopSpec single | 2.740 / 2.787 | 2.633 / 2.686 | 1.787 / 1.804 | 1.731 / 1.755 | 1.889 / 1.905 |
| LoopSpec dual | 3.000 / 3.060 | 2.861 / 2.927 | 2.862 / 2.928 | 2.604 / 2.684 | 3.346 / 3.422 |
| CopyLoop | 3.424 / 3.507 | 3.107 / 3.188 | 2.375 / 2.416 | 2.118 / 2.163 | 3.350 / 3.426 |
| LoopCache M1 | 2.979 / 3.037 | 2.857 / 2.922 | 1.790 / 1.807 | 1.739 / 1.763 | 1.885 / 1.901 |
| LoopCache M2 | 1.522 / 1.530 | 1.472 / 1.480 | 1.265 / 1.269 | 1.221 / 1.226 | 1.457 / 1.464 |
| LoopCache M3 | 1.698 / 1.709 | 1.578 / 1.589 | 1.346 / 1.351 | 1.226 / 1.231 | 1.550 / 1.558 |
| LoopFill | 3.296 / 3.371 | 2.637 / 2.691 | 2.631 / 2.685 | 1.840 / 1.869 | 4.943 / 5.133 |
| PackLoop packed | 3.570 / 3.661 | 3.323 / 3.418 | 2.256 / 2.291 | 2.096 / 2.139 | 3.316 / 3.390 |

| 档位 | A800 编号 | 按数据集汇总 |
| --- | ---: | --- |
| Ouro-1.4B 深度 1，B=8 | 5 | [JSON](native_ouro14_historical_b8_rerun_summary.json) |
| Ouro-1.4B 深度 1，B=16 | 5 | [JSON](native_ouro14_historical_b16_rerun_summary.json) |
| Ouro-1.4B 深度 2，B=16 | 7 | [JSON](native_ouro14_d2_historical_b16_summary.json) |
| Ouro-1.4B 深度 2，B=32 | 7 | [JSON](native_ouro14_d2_historical_b32_summary.json) |
| Ouro-2.6B 深度 2，B=4 | 4 | [JSON](native_ouro26_d2_historical_b4_summary.json) |

集群封存目录为 `/gx/LoopSpec_bench_main_64dfe65.4q4axLlP/ready/morning-certified.jmrXMZIs/`。其中 `sealed/coverage.json` 的 SHA-256 为 `4411d440a449b782e59e502d8697ac56f2a5a04299cc469038da66f5fc270fd8`，`sealed/overall.csv` 为 `e3972494873180640ae30ad73e7856a6749fbc24151a03d6932fbded357c1553`，`participation.json` 为 `e76a80d72449cd135cb9719c1546404ca568f127cb271aa10a853d32815a0274`。这些固定批、FP16、greedy 结果不代表 LoopFill 或 PackLoop 的论文协议倍率。
