# Ouro-1.4B 草稿深度 1 的 A800 固定批加速

[下载交互式 HTML 报告](a800-report.html)。下载后可离线打开，按 Batch Size、模型、草稿深度和指标浏览固定批、LoopFill 消融及论文负载、PackLoop 持续并发结果。

同一张 NVIDIA A800 上以 FP16 运行 SGLang ModelRunner。历史面板的每次批推理使用同一条冻结输入填满 batch，并生成 128 个 token。B=1 执行 10 次，B=2、4、8、16、32、64 各执行 9 次，合计 64 次。每次采用共享全深度 SGLang AR，各方法各计时一次。七档的九个方法都通过了逐 token 校验。

![Ouro-1.4B 七档 batch 加速](ouro14_d1_batch_speedup.png)

[PDF](ouro14_d1_batch_speedup.pdf) · [加速数据和收据摘要](ouro14_d1_batch_speedup.csv) · [冻结条目和输入 SHA-256](ouro14_d1_historical_inputs.csv)

B=1 时，LoopFill 端到端为 3.83×，PackLoop 为 3.75×。B=64 时，LoopCache M1 为 2.12×，PackLoop 为 2.06×，LoopFill 为 0.77×。这组数据采用固定批历史面板。SpecBench 和 GSM8K 论文专项采用连续队列，各自记录端到端吞吐或稳定补位窗口的吞吐。

测量使用提交 `d42bb17ab5fc6983ad5aad4609850621a9a0be33`。全矩阵冻结计划摘要为 `1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc`。

## 独立面板

独立面板的每次批推理使用同一数据集中的不同请求。B=1、2、4、8 各执行 10 次，B=16、32 各执行 9 次，B=64 执行 6 次，共 64 次批推理。七档均在同一张 A800（GPU 5）上使用同一运行配置。每批执行一次共享全深度 SGLang AR，各方法计时一次，九种方法在全部批次中逐请求、逐 token 匹配 AR。

![Ouro-1.4B 独立面板七档 batch 加速](ouro14_d1_independent_batch_speedup.png)

[PDF](ouro14_d1_independent_batch_speedup.pdf) · [63 个加速点和收据摘要](ouro14_d1_independent_batch_speedup.csv) · [64 次执行的请求 ID、顺序和 token 摘要](ouro14_d1_independent_inputs.csv)

PackLoop 在独立面板的七档端到端吞吐均领先，B=1 时为 4.92×，B=64 时为 2.00×。LoopFill 在 B=1 时为 4.74×、B=32 时为 1.34×、B=64 时为 0.83×。

## 完整固定批矩阵

三种模型、各两个草稿深度、两个面板共 **84 档**。每个模型、深度和面板在七档 batch 上合计执行 64 组冻结批推理。全矩阵共 768 组，所有 **756 个方法档位**均逐 token 匹配各组同卡共享的全深度 SGLang AR。最后补测的四档 Huginn B=64 全部完成。

[完整加速比和吞吐率](fixed_batch_performance.csv) · [84 档验收状态和收据指纹](fixed_batch_status.csv) · [冻结执行计划](frozen-plan.json.gz)

[精简原始证据包与校验方法](evidence/README.md)

性能表同时给出端到端吞吐和仅解码加速比。Huginn B=64 历史面板的两行 PackLoop 成绩附有成本估计来源和测量覆盖。两档独立面板复用 GPU 6 的完整成本表。主矩阵汇总 SHA-256 为 `38ac43739b2986e3e04d04a0e0d52e1ad976e261053b0bb42f40b396bcf0c5a7`。
