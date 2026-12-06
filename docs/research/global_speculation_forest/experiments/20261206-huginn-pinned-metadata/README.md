# Huginn pinned metadata 上传：公共底座开发对照

根据 B64 Nsight 剖面，检查 ordinary DECODE metadata 直接 CUDA tensor
构造带来的串行等待。此实验不改变候选、循环深度、可见 KV、coda 读写规则、
tensor 值/形状/dtype 或 attention/GEMM 算术；不把它当作独立论文创新。
若有效，应给所有兼容 baseline 共用。

只使用原独立负载 B64 的 slot-00，每模式一次批推理，
不是正式跨 batch 的 64 次计划。两个模式分别为原 blocking 构造、
pinned CPU tensor + 同 stream nonblocking copy；每模式测 AR、
WaveFront、forest_full 三个方法，各自以同卡完整 SGLang AR 对照。
每请求输出 128 token、warmup4，每个方法仅计时一次；没有新增校准或重复测速。
两模式依次使用同一张空闲 H800，无占卡进程。

实现仅给 bridge 原 DECODE metadata 的两个 GPU tensor 构造增加可选 uploader。
默认路径仍调用原 `torch.tensor(..., device=...)`。pinned 路径保持每个 CPU
源 tensor 不变并持有引用，直到该 copy 后记录的 CUDA event 确认完成，
才允许释放；记录 outstanding/peak host bytes 和 pending count。
mapping 使用同一 CUDA stream，跨 stream 调用直接拒绝。
模式仅可在没有活动请求时切换，关闭前等待其未完成 DMA。
EXTEND/prefill/native PackLoop 的专用准备不在本轮优化范围内。

该改动没有改变浮点运算，因而本轮要求完整输出和工作计数严格一致；
若出现差异，先按实现/异步所有权问题排查，不能直接归为可接受的 kernel 精度漂移。
原始 tokens、输入、参数、耗时、上传计数、外部 GPU 进程观测和失败信号逐模式保存。
每模式完成后立即上传精简原始证据至独立 n32 并读回校验，发布 GitHub main。

任何单个开发批次的提升都不是正式 64 批收益或 SOTA 结论。
后续若成立，仍需在公共 AR 和兼容 baseline 上统一启用后验证，
并继续检验独立于 LoopFill 的执行机制。
