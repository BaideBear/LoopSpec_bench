# 按置信度省略额外中间读出

B64 的深层反馈开发实验中，Huginn R8/16 比 WFD8 减少串行步数，但实际吞吐更低。
Winner-only 又减少了废弃行，却进一步退化。下一项假设是：额外 coda/LM head 的成本可能抵消反馈收益。
这不是已由 Huginn profiler 证明的结论；已有 Ouro trace 不能直接替代 Huginn 测量。

可选参数 `skip_feedback_confidence=0.8` 在同一节点已有 Top-1 概率达到 0.8、且该子节点仍驻留时，
省略后续 draft 读出请求。第一个读出、完整 target 读出以及所有必需的 recurrent core 均保留。
低置信节点继续读出并更新候选；若旧子节点被全局剪枝删除，也恢复读出以提供新提案机会。
这只是基于早期预测的启发式，允许高置信预测错误和非单调变化；所有输出仍需完整目标验证。

首轮预先固定阈值 0.8，不做校准或阈值搜索。对照 R8、无条件 R8/16、条件 R8/16 全局 N4、
相同条件读出的逐请求 N4，以及共享 AR/WFD。先看 B64，再决定其他 batch；一次计时，开发输入独立于 mixed64。
分别记录实际 executed/skipped readout 数、串行步数、全部计算行、剪枝预算转移和端到端吞吐。
必须有匹配逐请求对照，才能判断跨请求预算的贡献。原九个基线和默认 Forest 行为保持不变。

## 执行器层面的核对与修正

8d9b657 的 Huginn 对照只减少了策略请求数。`SGLangHuginnExecutor.advance` 仍在每个已声明的
coda 深度执行所有行，以写入后代 attention 所依赖的 KV；原 coda 路径也仍为这些行计算 LM head。
因此 readout_gates 的 skipped 不是物理 coda 或词表投影的省略数，不能以约 58% 的请求减少
声称省掉了约 58% 的对应 GPU 计算。之前的措辞已修正，原始计数和测速结果保留。

新增独立执行控制在原生 post blocks/归一化完成后、原生 SGLang LogitsProcessor 之前选择需要
logits 的行。全部 coda KV 仍写入；空选择不运行词表投影，非空选择调用同一个原生 logits processor。
它仅支持单卡普通 decode，prefill 和原始默认路径不变。另记 coda_rows、vocabulary_rows、
requested_rows，区分策略省略与真正的 head 工作削减。上线收益仍需实测，不能由该修正直接推导。
