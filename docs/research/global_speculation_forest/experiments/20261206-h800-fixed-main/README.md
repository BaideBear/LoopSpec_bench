# H800 固定批主实验补齐

用户最终范围：仅固定批主实验。优先新增 Huginn-3.5B 单草稿深度 2，
随后 Huginn 深度 4、8；Ouro 仅 1.4B 深度 1。
各配置覆盖历史与独立面板、B=1/2/4/8/16/32/64。
不运行 LoopFill N 消融、SpecBench 连续负载、单请求补充负载、
PackLoop 持续并发或算子探索。

Huginn 深度 8 独立面板已经完成 64 批，其原始归档与独立审计保留复用；
B2/B8 的外部 GPU 干扰风险继续标出。
新增七个面板，各 64 批，共 448 批；每方法每组计时一次，
128 输出 token，请求顺序与输入 token 沿用原冻结计划。
每个面板的跨 batch 配额仍为 10/10/10/10/9/9/6。
九个方法使用同卡、同输入、全深度 SGLang AR，warmup4 不计时。

新深度 2 是原面板的明确扩展，不冒充原论文报告过的配置。
WaveFront、LoopSpec、CopyLoop、LoopCache 的单草稿深度为 2；
LoopSpec-dual 使用 (2,4)，LoopFill 仍固定 (4,8)/N=16，
PackLoop 的实际浅层执行深度为 2。
PackLoop 不重新校准：保留原深度 4 调度成本与宽度文件，
明确记录其跨深度、跨硬件近似；这些成本不作为 H800 实测耗时。
其他原档位也显式披露 A800→H800 调度成本迁移。

深度 2 的 LoopSpec-dual 理论活跃树上界为每请求 2583 行。
若其 KV 下界已超过物理 GPU 预算，单独记录
`KV_CAPACITY_PRECHECK`，不把该容量预检称为 CUDA OOM。
其余方法保持原 batch 执行；不填 0×，不缩小 batch。
实际 CUDA OOM、容量拒绝、进程信号、token 不一致分别保存。

执行入口：`scripts/run_h800_fixed_main.py`。
所有新增文件位于 n33 的 `/data0/gs/LoopSpec_bench_H800_20261205`，
冻结 baseline checkout 保持原样；仅更新 research checkout。
最多两张空闲 H800，等待期间没有 CUDA context、占卡或空转进程。
每个完成组保存密封 token 见证、输入/源码/设备绑定，
直接上传独立 n32 存储并 GET/SHA 核验，随后通过原发布器提交 main。
输入包按 cell 单独归档，避免在每组中重复调度成本表。

本文是执行协议；只有原始结果与终态审计能证明完成。
