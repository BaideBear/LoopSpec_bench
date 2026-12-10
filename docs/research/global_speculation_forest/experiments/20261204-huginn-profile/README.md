# Huginn B64 的真实执行轨迹

版本 8d9b657，新集群 GPU6，三份 Nsight Systems 轨迹顺序采集；GPU7 的模型服务只驻留待命。
相同 16 条开发输入，每请求 128 token；各捕获 128 次 recurrent forward（序号 32–159）。
共享 AR 和被分析方法输出一致。诊断收据的 speedup/token/s 已设为空，不能用这些耗时填入测速表。
不同方法在相同 forwards 数内完成的 token 数不同，因此下表不是同工作量吞吐对照。

| 诊断量 | WFD8 | R8/16 N4 | 条件 R8/16 N4 |
|---|---:|---:|---:|
| 捕获的 recurrent 行数 | 26816 | 33312 | 33312 |
| 每 forward 峰值行数 | 252 | 308 | 308 |
| Recurrent kernel 合计 ms | 1022.8 | 1272.8 | 1272.0 |
| Coda kernel 合计 ms | 52.8 | 81.1 | 80.7 |
| Decode 元数据 NVTX 包含时间 ms | 394.5 | 482.2 | 463.9 |
| Forest plan NVTX 包含时间 ms | 无该标记 | 213.1 | 190.7 |

GPU kernel 按 CUDA API correlation ID 对应的最内层命名 NVTX 区域归属，非按异步 kernel 的开始时间猜测。
NVTX 时间包含嵌套调用、同步和 profiler 开销，不能相加或视作未插桩的独占 CPU 时间。
窗口中 CUDA kernel 活跃时间占约 41–45%，不是整次推理或设备总体利用率。

可确认的两点：

- 条件读出没有省下 coda/head 计算。执行代码仍为全部 KV 行运行原生 coda 与词表投影；
  此窗口的两版 recurrent 行完全相同，coda kernel 合计也几乎相同。这促成选择性词表投影对照。
- N4 的前沿比原 WFD8 更宽。下一步取 T/R=4，比较含根四个 cell 的全局/局部预算，
  不再只依据平均 gamma 评价成本。具体见 [行预算控制](../../row_budget_control.md)。

条件版本的 prelude 存在约 251 ms 的最长 NVTX 范围；该轨迹同时记录约 238 ms 的单次 cudaMalloc。
这支持存在分配长尾，不能归因为 kernel 编译，也不能据此估计未插桩测速应该减掉多少时间。

本目录保存原始诊断收据、三类 Nsight CSV、分析脚本、分析 JSON 和服务器备份校验。
原始 nsys-rep 已直接保存到新集群持久存储并整包回读 SHA-256 核对；压缩包约 1.97 MiB。
派生 SQLite 不重复入 Git。重建分析需先从 backup.json 对应归档恢复 nsys-rep 并用 nsys stats 导出 SQLite。

`selective-smoke-failure` 保存初版 4c0f67b 的短验证失败：SGLang eager runner 重建 ForwardBatch，
丢弃了未注册的行选择属性，造成 logits 行数与请求数不同。这是运行时形状错误，**不是 OOM 或精度漂移**；
没有 B64 成绩。后续 c6db376 改为串行 post 调用范围内传递选择，增加返回行数断言与清理检查。
