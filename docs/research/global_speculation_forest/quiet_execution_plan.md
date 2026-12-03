# 下一层执行优化：复用 quiet 窗口的 KV 路径元数据

状态：代码路径核对后的设计，尚未实现或测速。它不属于已完成的调度合并结果。

调度合并仍逐次调用 `executor.advance`。每次 `SGLangRecurrentDecode._stage` 都重新
检查完整物理 KV 路径、建立 padded mapping、上传 token/长度/写位置。
现有 Nsight 轨迹记录了这一区域较长的包含时间；它有嵌套 GPU 调用和 profiler 开销，
不能直接当作可以消除的独占 CPU 时间。

首项实现应限于当前专用 Huginn compact arena 的连续物理租约，不直接打开
LoopSpec 的单请求 graph allocator。该 arena 已断言 `_slot_ids[i] == i+1`。
当所有 lane 同步多执行一次、且中间没有读出/提交/剪枝时，每个有效物理 KV 地址
都增加同一个 `capacity`，token、position、有效路径长度和请求归属保持不变。
这是复用元数据的依据；非连续物理租约不能采用这个偏移公式。

建议的分阶段验证：

1. 增加显式 `advance_quiet`，先只让它调用现有逐次 executor，证明 Runtime 的
   交接、实际 core 数、计算行和失败清理不变；所有优化默认关闭。
2. 初始化新节点与 prelude 后，将窗口内完整路径验证和 CPU 元数据上传合并一次。
   逐 core 调用仍走同一个原生模型，只在 GPU 上移动有效 mapping 与写地址。
   checkpoint 边界继续走原路径，包括不需要 logits 但必须写入 coda KV 的边界。
3. 检查每一次实际 physical read/write、目标前缀深度、回滚、不同请求长度、EOS、
   空输出预算、跨窗口状态生命周期，以及无效租约/越界被拒绝。AR/WFD/Forest
   都有同卡对照；不使用改变算法的结果来解释公共执行层的优化。
4. 只有这些检查和端到端结果支持后，再设计专门 CUDA Graph。图输出是静态缓冲，
   不能作为节点永久 hidden 的不可变 view；必须明确复制或持久状态所有权。

另一个独立算法方向是按请求剩余工作调整跨请求候选权重。当前 B64 N3 的平均请求
串行 loop 为 1150.5，最长为 1320；WFD8 为 1236.5 与 1424。
这表明平均工作和 batch 完成尾部需要分别观测，但不证明重新分配一定能缩短尾部。
如探索该方向，应保持公共执行器相同，只使用在线已完成 token 和公开预算，
保留祖先闭包和每请求精确根；不能利用尚未产生的 target 或正式评测的答案调参。
