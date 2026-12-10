# 四种 IFM loop MoE：LoopSpec 接收率

新增 Ouro、Middle、Middle + input injection 三种已训练模型；同轮重测 Huginn。均为 IFM Part I 的 500B 训练 token 端点，约 8.78B 常驻、1.56B 激活参数，25 专家、top-2。这些是同一模型系列的不同结构，不代表多个独立模型家族。

所有模型使用相同的 GSM8K、MATH-500、HumanEval 前 5 题与完全相同的输入 token ID；greedy、batch=1、BF16、每题固定 128 输出 token，首个 prefill token 不计入接收率。无 draft 的同适配器全深度 AR 作为输出一致性基准；另做官方完整前缀 BF16 与关闭 TF32 的 FP32 对照。

草稿采样时机与完整验证时机逐模型列在下表。循环次数不等于包含 prelude/coda 后的总计算量。Huginn 旧实验在第1次循环后采样 x1、第4次循环后采样 x2，第8次循环后完整验证，联合接收率 39.74%；本表改为第2次循环后采样 x1、第4次循环后采样 x2，第8次循环后完整验证，以本轮结果作直接对照。

| 模型 | 循环结构 | 初态 / 注入 | 草稿采样与完整验证时机 |
| --- | --- | --- | --- |
| [MoE Ouro](https://huggingface.co/IFM/LoopedLM-P1-moe-ouro-500b) | 0 prelude + 28 core × 4 + 0 coda | input / none | x1 第1次、x2 第2次循环后采样；第4次循环后完整验证 |
| [MoE Middle](https://huggingface.co/IFM/LoopedLM-P1-moe-middle-500b) | 8 prelude + 12 core × 8 + 8 coda | input / none | x1 第2次、x2 第4次循环后采样；第8次循环后完整验证 |
| [MoE Middle + input injection](https://huggingface.co/IFM/LoopedLM-P1-moe-middle-input-injection-500b) | 8 prelude + 12 core × 8 + 8 coda | input / diagonal | x1 第2次、x2 第4次循环后采样；第8次循环后完整验证 |
| [MoE Huginn](https://huggingface.co/IFM/LoopedLM-P1-moe-huginn-500b) | 8 prelude + 12 core × 8 + 8 coda | normal / diagonal | x1 第2次、x2 第4次循环后采样；第8次循环后完整验证 |

## 三数据集合计

| 模型 | x1 采样时机与接收率 | 较深单草稿采样时机与接收率 | 双草稿联合接收率 | 联合命中 / 验证 | 截至首 EOS 联合接收率 | 与自身 AR 完整一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MoE Ouro | 第1次循环后采样：8.71% | 第2次循环后采样：15.33% | 16.33% | 311/1905 | 16.92% | 45/45 |
| MoE Middle | 第2次循环后采样：39.74% | 第4次循环后采样：49.03% | 56.69% | 1080/1905 | 56.69% | 45/45 |
| MoE Middle + input injection | 第2次循环后采样：31.39% | 第4次循环后采样：34.38% | 42.36% | 807/1905 | 40.46% | 45/45 |
| MoE Huginn | 第2次循环后采样：23.88% | 第4次循环后采样：29.92% | 35.43% | 675/1905 | 35.26% | 45/45 |

## 按数据集的双草稿联合接收率

| 模型 | GSM8K | MATH-500 | HumanEval |
| --- | ---: | ---: | ---: |
| MoE Ouro | 19.21% | 11.50% | 18.27% |
| MoE Middle | 49.76% | 59.53% | 60.79% |
| MoE Middle + input injection | 41.42% | 44.41% | 41.26% |
| MoE Huginn | 40.16% | 29.45% | 36.69% |

## 官方前缀与精度核对

| 模型 | BF16 官方前缀 argmax 一致 | FP32、关闭 TF32 argmax 一致 | FP32 最大 logit 绝对差 |
| --- | ---: | ---: | ---: |
| MoE Ouro | 45/45 | 12/12 | 4.3869e-05 |
| MoE Middle | 43/45 | 12/12 | 3.14713e-05 |
| MoE Middle + input injection | 42/45 | 12/12 | 3.05176e-05 |
| MoE Huginn | 44/45 | 12/12 | 2.86102e-05 |

共 60 条无 draft AR、180 条投机请求，其中 180 条投机输出与各自 AR 完全一致。每个设置、每个数据集共 635 次最终验证；排除 prefill 首 token 和被丢弃分支上未完成验证的草稿。联合命中指 x1 或 x2 与完整 target argmax 相同。

原生类、权重、router、专家、初态与注入均保留；RMSNorm 使用官方 CUDA 源码。A800 使用相同 PyTorch SDPA 和官方 sequential expert GEMM 后端；LoopSpec 调度器未修改，lane 逐个执行。这是接收率测试，不报告服务吞吐量或加速比。

BF16 的完整前缀重算与缓存路径可能因运算形状出现数值差异，表中单独保留。FP32 使用原始 BF16 权重上转，分别对每个数据集首题的完整提示检查前 4 个输出位置；该控制不等于 BF16 全序列等价。固定长度结果含 EOS 后输出；CSV 另给出截至首个 EOS（含 EOS 决策）的统计。本轮不评估数学准确率或 HumanEval pass@1，也不据此把模型间差异单独归因于 MoE。

## 复现与数据

先按[原生适配说明](ifm_model_adapter.md)准备环境、固定 IFM 源码和 Huginn 权重。然后 source `scripts/ifm_env.sh`，运行 `scripts/prepare_ifm_suite.py --download`，再运行 `scripts/run_ifm_suite.py --gpus 0,1,2,3,4,5,6,7`。模型 revision、manifest、IFM/LoopSpec commit、环境版本及测量源码哈希均记录在汇总文件中。准备与启动阶段需要联网/GPU 权限，所有写入限定在项目内。

[汇总与来源哈希](benchmarks/ifm_moe_suite_20261127/summary.json)、[CSV](benchmarks/ifm_moe_suite_20261127/acceptance.csv)、[逐请求 token 和验证事件](benchmarks/ifm_moe_suite_20261127/requests.jsonl)、[精度对照](benchmarks/ifm_moe_suite_20261127/precision_controls.json)、[测量源码快照](benchmarks/ifm_moe_suite_20261127/adapter_sources.json)。
