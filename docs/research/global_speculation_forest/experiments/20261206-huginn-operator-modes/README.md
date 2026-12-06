# Huginn 普通 DECODE 算子模式：开发筛选

2026-12-06，固定批主矩阵执行并归档完成后启动。目标是测量当前确定性
算子约束下的开销，判断是否值得进一步研究循环执行系统；这不是新算法贡献，
也不是正式 64 批面板或同所有原生实现的 SOTA 验证。

首轮只取原冻结独立负载 B64、B1 各自的 slot-00，输入 token、输出预算 128、
种子、目标循环深度 32、草稿标签 8 保持原计划。每个成功方法只计时一次，
warmup4 排除。每个 B 的两种算子模式顺序执行，使用同一物理 GPU，
各模式各自测完整深度 SGLang AR。最多同时两张空闲 GPU，无占卡进程。

方法为 AR、WaveFront、LoopSpec、LoopSpec-dual、CopyLoop、
含 shared-coda 的 `forest_full`。普通 Triton DECODE 下比较
`enable_deterministic_inference=True/False`，其余设置一致：
BF16、compact KV、prompt KV 共享关闭、CUDA Graph 关闭、
native PackLoop 与 unified decode 关闭。循环缓存和原生 PackLoop 不在本轮覆盖内；
不能将本轮结论直接应用于它们。

## 数值证据与计时分开

`bench/recurrent/operator_witness.py` 在 AR warmup 中捕获一次普通解码 core。
捕获必须在完整 prefill 返回后，前缀非空且已物化，读地址不得与当前
forward 的任何写地址重叠。未完成 prefill 的后续行不具备捕获资格。
捕获 token、位置、hidden、注入状态和各 recurrent 层的完整前缀 KV。

两模式均复用同一个捕获文件，在宽度 1、B、4B 重放同一状态；
写地址互异且与前缀不重叠，每次重放后核实前缀未被改写。
同时比较模式内 width1 与所有更宽矩阵的每一行，以及两模式的对应输出。
必须有非空、多宽度、完整 hidden 和 KV 字段，禁止空集合自动通过。
输出原始张量、有限性、精确相等与 max/mean absolute difference。

此见证控制了一个 core 调用的输入依赖，能定位该固定状态下的算子/矩阵形状差异；
有限且可比较不代表数值等价，更不证明完整生成轨迹普遍等价。
最终输出的漂移、实际工作计数和前后外部 GPU 进程观测单独保留。
跨模式的 token 漂移不自动记作算法错误，也不自动宣告全部属于 kernel 精度。

## 保存和下一步规则

每完成一个模式的六臂开发组，立即将压缩证据上传到独立 n32 存储并读回 SHA。
原始张量单独保存，GitHub 只发布去除张量的精简包及原包摘要；
源码、运行参数、输入和完成/失败状态同时归档。保留 OOM 与原生异常原始信号。
主矩阵及旧未执行的探针原稿保持不变。

若算子模式仅改变普通执行地板，收益应给所有可用 baseline，
不能只给候选后宣称创新收益。本轮结果只决定后续是否值得做完整
固定 64 批验证及机制研究；不把开发 slot 的最高点混入正式曲线。
