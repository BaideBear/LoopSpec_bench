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

## 已完成的三个剖面

三个方法均在同一物理 H800 上完成一次采集。完整输出 token 与原确定性开发组一致，loop rows、loop steps、recurrent forwards 也全部一致，前后没有记录到外部 GPU 进程。原始报告和精简证据已发布 main 并在独立 n32 读回。

| 方法 | 窗口平均行数/core | 窗口 ms | kernel union ms | CUDA 活动比例 | attention stage1 合计 ms |
|---|---:|---:|---:|---:|---:|
| ar | 64.00 | 230.625 | 170.762 | 74.06% | 28.712 |
| wavefront | 212.62 | 386.338 | 293.432 | 75.99% | 103.085 |
| forest_full | 233.62 | 439.709 | 312.529 | 71.12% | 117.124 |

AR 的 GPU kernel 时间主要由 GEMM 构成；WaveFront、forest_full 中 attention stage1 排在单 kernel 时长首位。三者的捕获工作量不同，上表不能用于推导端到端谁快或多少倍。

另一个待核查点是 decode_metadata 的 inclusive CPU 范围：AR 9.68ms、WaveFront 82.56ms、forest_full 100.72ms。该范围包含 CUDA 同步等待，不能全部解释成可消除的 CPU 准备时间。当前 `_stage` 用直接 CUDA tensor 构造传入每行路径和标量字段；下一控制实验可保持值与形状完全相同，检验显式 pinned 异步上传能否减少串行等待。这个公共执行优化即使有效，也应对兼容 baseline 开放，不作为独立论文创新。

更接近独立机制的下一方向是只读 recurrent KV 前缀的物理复用：多个 ready queries 在同一深度读到完全相同的路径前缀时，减少重复路径准备及 attention 读取。必须保持每个 query 的原可见 KV，不改变 coda 上下文、不改变候选和提交规则；先量化收益，再核查与已有 PackLoop 原生链式打包的差异，不能提前宣称新颖性或 SOTA。

AR 原验收失败来自 tuple/list 容器比较。原始剖面与失败包均保留；CPU 校正重新对照序列、摘要和工作计数，证明原数据有效，没有重跑 AR 模型。校正收据单独保存在 ar-qualified 包中。后续两组使用修正后的检查。

[详细 HTML](report.html) · [独立核验与 kernel/API/NVTX 明细](audit.json)
