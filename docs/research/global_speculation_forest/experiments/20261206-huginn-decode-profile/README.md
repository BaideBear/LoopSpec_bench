# Huginn B64 实际解码剖面

在固定批主矩阵和算子模式开发筛选完成后启动。本轮定位实际执行开销，
不计入正式速度结果，不是新算法、校准或重复 A/B 测速。

使用原冻结独立负载 B64 的 slot-00，目标深度 32、草稿标签 8，
每请求输出 128 token，warmup4。确定性 SGLang 普通 DECODE、
compact KV、prompt KV 共享关闭、native PackLoop/统一 attention/图关闭，
与此前确定性开发组保持相同模型、策略、输入与环境。

AR、WaveFront、含 shared-coda 的 forest_full 顺序在同一物理 H800 上运行。
每次先接纳空闲 GPU 并持有跨 Nsight 子进程的同一 advisory lease；
没有占卡进程，不与其他本任务的 GPU 作业并行。每个方法仅采一次。

## 采集与核验

Nsight Systems 2023.4.4 已通过项目 CUDA 13 环境的最小兼容性检查：
实际得到 CUDA kernel、API 和 NVTX 事件，不能仅凭进程退出码认定兼容。
模型诊断在 warmup 后，将第 128 个实际 DECODE core 调用作为窗口起点，
采集其后 64 个物理 core 调用。EXTEND prefill 不计入 ordinal，
quiet window 内部 `_core` 逐次计数，避免仅包裹 `advance` 漏掉主体工作。
同时标注 recurrent/coda/prelude、attention metadata、decode metadata、
路由、读出选择和策略准备/推进。

完整 128-token 输出及 loop rows、loop steps、recurrent forwards
必须与此前未剖析的确定性开发组一致。单独记录计时前后的外部 GPU 进程。
不保存可被误用的端到端加速比；profiler 时间只解释这一个短窗口。

## 分析边界

从导出的 SQLite 校验唯一完整 capture_window 和非空 GPU kernel 表，
计算裁剪到窗口内的 kernel union、kernel+copy/memset union，
保留 top kernels、CUDA API、NVTX inclusive wall duration，
通过 launch correlation 将 kernel 对应到发射时的内层 NVTX 范围。
无法唯一对应的部分标为 unattributed。

窗口起点位于一个 core 内，终点在最后一个 core 完成后，未覆盖完整 token 边界。
不同算法的 64 个 core 也不代表相同的提交 token 数。Profiler 自身会扰动执行；
GPU 事件空隙不是可以直接消除的 CPU 开销，inclusive CPU 范围也不能相加成墙钟。
kernel 时长不能单独证明带宽/算力利用率或优化的因果收益。

每个方法完成后立即将原始 `.nsys-rep`、输入、输出核验、运行环境和日志
上传独立 n32 并读回 SHA；GitHub 发布精简包和原包指针。
不把可从 `.nsys-rep` 重新导出的 SQLite 再重复备份。失败阶段和原始信号单独保留。
