# Ouro-1.4B 草稿深度 1 的 A800 固定批加速

同一张 NVIDIA A800 上以 FP16 运行 SGLang ModelRunner。历史面板的每次批推理使用同一条冻结输入填满 batch，并生成 128 个 token。B=1 执行 10 次，B=2、4、8、16、32、64 各执行 9 次，合计 64 次。每次采用共享全深度 SGLang AR，各方法各计时一次。七档的九个方法都通过了逐 token 校验。

![Ouro-1.4B 七档 batch 加速](ouro14_d1_batch_speedup.png)

[PDF](ouro14_d1_batch_speedup.pdf) · [加速数据和收据摘要](ouro14_d1_batch_speedup.csv) · [冻结条目和输入 SHA-256](ouro14_d1_historical_inputs.csv)

B=1 时，LoopFill 端到端为 3.83×，PackLoop 为 3.75×。B=64 时，LoopCache M1 为 2.12×，PackLoop 为 2.06×，LoopFill 为 0.77×。这组数据采用固定批历史面板。SpecBench 和 GSM8K 论文专项采用连续队列，各自记录端到端吞吐或稳定补位窗口的吞吐。

测量使用提交 `d42bb17ab5fc6983ad5aad4609850621a9a0be33`。全矩阵冻结计划摘要为 `1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc`。
