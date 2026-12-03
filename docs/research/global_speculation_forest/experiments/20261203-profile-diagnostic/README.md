# 保留的短诊断：不是测速成绩

本目录保存优先级调整前已完成的一次 `all8split` Nsight 采样，以及后续 `tree8` 未获 GPU
空闲准入的失败日志。没有为本次归档重跑 GPU profiler。

代码 `69e08d26f8ccee703471f52edf1774ae6ec598b8`，Ouro-1.4B FP16、B64，
第 16 个 core 窗口开始采集 32 次 core 调用。收据角色为 `diagnostic_trace_not_timing`，
受 profiler 影响的吞吐和加速比已清空，不能进入测速图或与正式成绩拼接。

`all8split` 正常退出；`tree8` 在 profiler 启动前报 `GPU must be idle at admission`，
属于准入拒绝，不是 CUDA OOM，也没有执行该臂。后续 WaveFront 采样未启动。
暂未完成多方法诊断对照，不从这一份 trace 推断布局或读出开销的因果差异。

保留 1.4 MB 原始 `.nsys-rep`、收据、日志和终态即可复查。
导出的 SQLite 是可重建的临时分析文件，不重复入库。
