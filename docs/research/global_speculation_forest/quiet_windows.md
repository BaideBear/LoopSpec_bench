# 连续无事件 loop 的调度合并

动机：固定 frontier 实验中约 87.5% 的 core forward 保持相同节点集合与顺序。
先验证能否跳过这些 forward 之间重复的 Python 调度，再考虑专门的图捕获。
本实现仍逐次调用原有 SGLang executor：不修改 attention、KV 分配、hidden state、
coda、target verifier，也没有打开原生单请求 CUDA Graph。

`Runtime(quiet_window=8)` 只合并严格位于读出检查点之前的连续 loop，默认值为 1。
即使某个可选 logits 已被门控跳过，仍在其配置的 checkpoint 前停止合并。
所有活跃请求必须同时被选中，没有分阶段的因果分组；连续到达与 chunked prefill
明确拒绝这一实验开关，避免改变调度公平性与到达 tick 的含义。

AR、WaveFront、LoopFill 提供显式 quiet horizon 和批量更新完成深度的回调。
Forest 只在有界、无正置信度阈值、按活跃请求预算、probability 排序且所有保留节点
均推进的 fast-prepare 配置启用；暂停执行预算、轮换 capacity 配额等模式退回单步。
窗口内无新提案、反馈、提交或剪枝；因此实际 lane、readout、KV 与逐步路径完全相同。
所有计算行、请求串行 loop、反馈门控、suffix 工作和按 16 loop 采样的剪枝轨迹继续计数。

新增 `quiet_scheduling` 区分实际 core forward 与调度回调：
`scheduler_steps + coalesced_forwards == recurrent_forwards`。
这里的 coalesced 数量是减少的调度轮数，不是减少的模型计算次数。
`max_span` 不超过预先固定的窗口上限；所有计数在计时区间内维护。

开发对照包括未优化/优化后的 AR、WFD8 和全局 N3 Forest，使用相同输入和同卡。
每臂只计时一次，不扫描窗口长度。不只给候选方法添加公共执行优化。
测试比较每一次 executor lane、实际提交、淘汰、输出、计算量、置信度反馈、
完整剪枝轨迹与 emission 证据，并使用深度敏感的假 Huginn coda 检查物理槽复用。
[首轮六臂结果](experiments/20261204-quiet-windows/report.html)已完成，模型工作和逻辑轨迹一致，
调度轮确实减少，但吞吐没有提升。独立 CPU 诊断发现新增通用 lane 复制开销，
[直接构造 quiet lane 的后续对照](experiments/20261204-quiet-direct/report.html)已完成：
Forest 单次吞吐提升 3.32%，仍比同轮最强 WFD8 低 1.78%。所有配对的模型工作与
逻辑轨迹相同。开关仍默认关闭，不改变正式 mixed64 输入或历史基线结果。
