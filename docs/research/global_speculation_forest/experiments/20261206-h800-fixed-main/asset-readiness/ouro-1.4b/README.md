# Ouro-1.4B 实际文件补齐

2026-12-06 检查发现，初始 Huginn 迁移只保存了 Ouro 的
`benchmark_manifest.json`。其中 `weights_verified=true` 记录的是原环境状态，
不能证明目标机器已有实际权重。本次在排队执行 Ouro 之前补齐依赖。

目标仍是 n33 的
`/data0/gs/LoopSpec_bench_H800_20261205/runtime/models/Ouro-1.4B`。
全部 9 个实际文件（2,874,177,533 字节）逐个核验大小与 SHA256；
文件列表摘要重算为
`ca13bf26ee68fffce462fd2340fcf1cd22d5310be8aa8bffa8341f01cd8666c4`。
原 `benchmark_manifest.json` 未改写，目标文件均为实际普通文件。

权重取自 n33 已有 checkpoint，其字节摘要与原冻结权重完全一致；
没有复用该旧 checkpoint 中经过修改的配置或模型代码。
缺少的 5 个小文件从 A800 的原固定版本经 n32 直达 n33，
模型与环境数据没有经过本机中转。旧模型与正在运行的 Huginn 均未修改。

同一运行环境的 CPU 检查成功加载 `OuroConfig` 和 `GPT2Tokenizer`，
`cuda_initialized=false`。这不是 HF AR 测试、校准或 Ouro GPU 测速。
Ouro 仍按原队列，在 Huginn 主实验之后执行。

[实际文件验收](readiness-receipt.json)包含逐文件摘要；
[证据包收据](proof-archive-receipt.json)对应 1,870 字节的独立 n32 PUT/GET
回读包，只含验收与 CPU 日志，没有模型权重。

后续[队列 CPU 检查](queue-cpu-check.json)又核验了两个面板的全部 14 个
已准备配置，共 128 批：输入文件与 cell 摘要、跨 batch 配额、每组请求数、
输入 token 的存在性、10 个执行方法、目标深度 4、草稿深度 1、
LoopFill 固定深度 (1,2)，以及 Ouro 不启用 Huginn 专用执行模式。
上游代码固定版本检查通过，CUDA 始终未初始化。该收据证明已准备输入的
静态一致性；GPU 加载、warmup、正确性与速度仍需按主队列实际执行后确认。
