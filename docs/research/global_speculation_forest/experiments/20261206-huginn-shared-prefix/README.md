# Huginn：只读 KV 前缀加载复用的开发筛选

动机来自 B64 单窗口剖析：扩大推测宽度后，DECODE attention stage1 成为
原型中最大的单个 kernel。先验证执行层的可消除冗余，不修改 LoopFill、
候选、深度、置信度分配或 coda 行为。本实现不是新颖性结论，后续仍需
与 PackLoop、共享前缀 attention 和相关循环推理系统逐项比较。

对同一请求、原生 split stride 相同、物理 KV 路径公共前缀至少64位置的
两个查询，仅共同加载整个公共 tile 的 K/V。每个查询仍独立计算
QK、softmax、PV、原生 split 归约；所有分歧 tile 逐查询加载。
保留原行序、query索引、KV路径、输出目的地和完整尾部。
不跨请求别名 KV，不修改初始循环状态、不降低32-loop目标。
未找到可复用对时直接使用原生 DECODE。原有安全检查继续生效。

先在同卡运行合成的只读kernel资格检查：非整tile公共前缀、分歧尾部、
不同长度、多个split、单例、不同head维度；逐行对比原生attention与
独立FP64 dense oracle，并确认KV未修改。通过才加载模型并测速。
核函数数值变化与调度/状态变化分别记录，不能用kernel误差掩盖错误前缀。

开发实验仅跑原冻结 B64 独立负载 slot-00 一次，输出128、warmup4。
AR、WaveFront、forest_full均开放该路径，使用其自己的同卡完整SGLang AR。
沿用上一轮已归档 pinned 控制，公共 uploader 一直开启；不重复控制测速。
每个新方法只计时一次。保留原始输出、时间、计算量、复用计数、
外部进程观测和原始失败信号。prepared common positions 是计划计数，
不能当成实际HBM流量或带宽测量。

每组完成立即独立备份至n32并校验，发布GitHub main。若B64无正收益，
不展开完整64批；若有收益，先核对完整输出和计算量，再扩展档位。
已有 shared-coda 原型的贡献继续单列。
