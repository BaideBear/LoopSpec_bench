# 前沿不变时复用整批循环状态

上一轮显式 gather/scatter 状态槽位在模型工作量不变时退化 12%–22%。本轮保留原逐节点
状态接口，只在连续 forward 的节点对象及顺序完全相同时，直接复用上一轮完整 hidden
与只读 injected 批次，不进行状态槽位搬运，也暂不拆分新的逐节点 hidden 视图。

前沿变化时先将最新输出拆回节点，再构造新的输入批次；暂停节点也能取得暂停前的最新
状态。请求关闭和模式切换会清空缓存。使用节点对象身份匹配，不能把同 request ID、
相同 token 或被重新分配的 KV slot 误认为旧节点。缓存开关与显式状态槽位开关互斥。

原生 Huginn 的 `RavenRecurrentExecutor.forward` 对 `(state.hidden, state.injected)` 做
`torch.cat` 后传给 adapter，后续块只更新新的 hidden，最后替换 `state.hidden` 字段；
没有写入 injected 原张量。Ouro 不含 injected。当前共同桥接器明确只支持 eager 调用，
不能把这项验证外推到复用固定输出缓冲区的 CUDA graph 路径。

CPU 检查比较每次 core 的完整输入，覆盖 AR、WFD、LoopFill、全局驻留剪枝、执行预算下的
暂停恢复、EOS、连续到达及请求 ID/slot 回收；Ouro 也检查 embeddings 与 core 输入一致。
计数记录 lookup、命中、直接复用的 hidden/injected 行，以及最终实际展开的 hidden 行。
完整结束时 `materialized_hidden_rows + hit_hidden_rows == loop_rows`，末尾状态也必须计入。

首轮 GPU 对照在同卡、同输入、同输出预算下比较 WFD、全局 Forest、逐请求 Forest 的开/关，
共享同轮完整 AR，每臂一次；先 B2 短验证，再 B64 开发批。只有模型工作相同、输出匹配且
实际命中计数成立后才解释速度变化。默认关闭，尚未进入正式 mixed64 验收。
