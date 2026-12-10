# 统一原生执行器的状态存储对照

当前 SGLang 原生循环执行器为每个节点保存一行 tensor view。每次 forward 又逐节点
取出 hidden（Huginn 另有 injected）并 stack，完成后再拆成视图。这个数据管理过程
发生在每个 recurrent loop；现有 Nsight 诊断也出现过分配长尾，但还不能据此量化本改动收益。

新增 opt-in `TensorStateBank` 按既有逻辑 KV slot 保存 hidden/injected。新节点先写入初始
状态，每轮按实际 lane 的槽位 gather，原生 core 完成后 scatter 回原槽位。精确根提交、
分支剪除、连续到达和槽位回收仍使用原分配器。已释放槽位再次使用前必须被新状态覆盖。
原模型、精度、attention KV、候选分配和 target 验证不变；不新增近似计算。

这样减少逐节点 tensor view 和 stack 管理，但增加 gather/scatter kernel 与持久张量存储。
只有 GPU 端到端对照能判断是否值得。CPU 用完整 core 输入的逐值相等检查覆盖 AR、WFD、
LoopFill、Forest 的剪枝/连续到达/回收；实际输出和工作量还需 GPU 检查。

该开关同时提供给 WFD、LoopFill、LoopCache 与 Forest 的共同 eager 路径，不只优化候选方。
首轮比较同卡同输入的 WFD 与 Forest 各自开/关，用同一完整 AR；结果仍为开发实验。
Native PackLoop 的独立执行路径尚未接入该存储机制，不能宣称所有运行时路径已优化。
原默认存储模式不变，开关只能在请求全部释放后切换。记录实际 gather/scatter 行数和分配字节，
分配 OOM 按原始信号记录，不缩 batch 或改成 0×。

## 首轮结果与下一项可证伪假设

[Huginn B64 GPU 实测](experiments/20261204-tensor-state-bank/report.html)否定了本版收益：
三个开/关对照的模型工作量完全一致，但显式槽位读写都明显更慢。本开关保持默认关闭。

下一项尚未实现的控制：当相邻 recurrent forward 的节点集合与顺序完全不变时，直接复用
上一轮完整 hidden 批次及只读 injected 批次，不创建逐节点视图，也不 scatter/gather。
前沿变化、暂停恢复、新节点到达、请求关闭或策略切换时，先正确展开上一批状态再构造新前沿。
必须核查原生 core 不会原位修改 injected，清除关闭请求的缓存，并覆盖请求 ID/slot 重用。
对照应记录真正省掉的 stack/view 次数、完整 core 输入逐值相等与相同模型工作量，
同时为 WFD 和 Forest 启用，不能通过只加速候选方降低对照公平性。
