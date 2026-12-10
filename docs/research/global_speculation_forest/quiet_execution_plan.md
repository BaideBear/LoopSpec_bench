# 下一层执行优化：复用 quiet 窗口的 KV 路径元数据

状态：已实现默认关闭的开发路径，[B64 十二臂同卡对照](experiments/20261204-quiet-execution/report.html)已完成。
配对计算与逻辑轨迹不变；优化后的 Forest/WFD8 分别为 488.3/484.7 token/s。
单次 0.74% 的差距不足以确认稳定算法优势。[B32/B16 对照](experiments/20261204-quiet-bands/report.html)
已完成；全局版超过优化后 WFD8 约 3.1%/6.9%，逐请求版又超过全局版约 3.1%/2.9%。
它不属于此前已完成的调度合并结果。

调度合并仍逐次调用 `executor.advance`。每次 `SGLangRecurrentDecode._stage` 都重新
检查完整物理 KV 路径、建立 padded mapping、上传 token/长度/写位置。
现有 Nsight 轨迹记录了这一区域较长的包含时间；它有嵌套 GPU 调用和 profiler 开销，
不能直接当作可以消除的独占 CPU 时间。

首项实现应限于当前专用 Huginn compact arena 的连续物理租约，不直接打开
LoopSpec 的单请求 graph allocator。该 arena 已断言 `_slot_ids[i] == i+1`。
当所有 lane 同步多执行一次、且中间没有读出/提交/剪枝时，每个有效物理 KV 地址
都增加同一个 `capacity`，token、position、有效路径长度和请求归属保持不变。
这是复用元数据的依据；非连续物理租约不能采用这个偏移公式。

分阶段验证：

1. 增加显式 `advance_quiet`，`serial` 对照仍逐次构建路径与调用普通 core staging，
   只在整个窗口持有连续 hidden/injected 张量。检查交接、实际 core 数、计算行和
   失败清理；所有优化默认关闭。
2. `metadata` 在初始化新节点与 prelude 后，将完整路径验证和 CPU 元数据上传合并一次。
   每次 core 仍走同一个原生模型，只在 GPU 上移动有效 mapping 与写地址，保持 padding 为零。
   每次使用独立的浅拷贝 ForwardBatch，防止继承上一轮 runner 附加的派生元数据。
   checkpoint 边界继续走原路径，包括不需要 logits 但必须写入 coda KV 的边界。
3. 检查每一次实际 physical read/write、目标前缀深度、回滚、不同请求长度、EOS、
   空输出预算、跨窗口状态生命周期，以及无效租约/越界被拒绝。AR/WFD/Forest
   都有同卡对照；不使用改变算法的结果来解释公共执行层的优化。
4. 只有这些检查和端到端结果支持后，再设计专门 CUDA Graph。图输出是静态缓冲，
   不能作为节点永久 hidden 的不可变 view；必须明确复制或持久状态所有权。

当前限制：仅 Huginn、普通 split decode、连续初始物理租约；与现有 tensor-state bank、
frontier cache、target-logit 审计和 pass timer 分开比较。对窗口内可能被追上的暂停祖先
显式拒绝，不仅检查第一步依赖。原 `advance` 计数的 profiler 拒绝新路径，避免漏掉
bulk 内部 core 后产生错误诊断。新增收据记录实际 bulk core/行、CPU staging 和 GPU
mapping shift 数，并与 Runtime 的实际 forward/合并调度计数交叉核对。

随后已验证**保留每请求局部 N3，再按置信度借用闲置额度**，
[三档开发结果](experiments/20261204-local-quota/README.md)显示平均请求步数下降，
但最长路径不变，B64 相对逐请求版退化约 2.9%，仍默认关闭。
逐请求对照的采样轨迹中，80 次采样有 43 次在丢弃候选时全局额度仍有剩余。
两阶段都使用同一 draft 路径分数和祖先闭包；精确根不参与候选竞争，总额度仍为
`N × active_requests`。保底仅保证当前候选获得局部额度，不能保证未来树与逐请求
版本相同，也不保证吞吐更好。必须与全局、逐请求及 WFD8 在同一执行层比较。

下一项未实现假设是按在线输出进度限制借用对象，并独立检查借用候选的有效 draft 支持。
当前数据只显示最终最长路径不变，不能用最终请求 ID 或未来目标答案选择借用对象。

尚未实现的另一项方向是按请求剩余工作调整跨请求候选权重。当前 B64 N3 的平均请求
串行 loop 为 1150.5，最长为 1320；WFD8 为 1236.5 与 1424。
这表明平均工作和 batch 完成尾部需要分别观测，但不证明重新分配一定能缩短尾部。
如探索该方向，应保持公共执行器相同，只使用在线已完成 token 和公开预算，
保留祖先闭包和每请求精确根；不能利用尚未产生的 target 或正式评测的答案调参。
