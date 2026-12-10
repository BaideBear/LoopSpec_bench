# 将 coda 缓存语义作为独立算法控制

原 Forest 为各 draft 深度保存独立 coda KV；已有 WFD、LoopCache M1 的策略则设置
`share_readout_cache=True`。Huginn 执行器在后一种模式只 prefill 最终深度 coda，
随后把 draft/target coda 写入同一个物理 timeline。已经提交的前缀保留完整深度值；
未提交的投机前缀使用最近一个检查点的 coda 值。它不是各深度精确 coda 的等价实现。

新增可选 Forest 参数只控制这一既有缓存路由，保留独立深度默认值。
这改变 draft 的上下文及置信度来源，必须作为算法变体单列，不能说成没有语义变化的 kernel 优化。
原始思路文档也把 LoopCache 式 draft KV 共享列为可后续独立验证的机制。

完整 target 提交仍为强制条件。验证关注：在 full-depth coda 读取一个 target 位置时，
其所有祖先 coda KV 必须已达到 target 深度，或在同一因果 forward 中先完成写入。
全局剪枝只删除后代闭包，不允许子节点在 recurrent 深度超过祖先；不同分支仍使用不同 slot。
CPU oracle 要覆盖 draft 误判、回滚、同轮父子写入、EOS、连续到达和 slot 回收，
GPU 则与同卡完整 AR 逐 token 比较。不能用“draft 可以近似”解释 target 不等价。

首轮固定 Huginn B64：AR、WFD8、独立 R8/16 N4，以及共享 R8 N4、共享 R8/16 N4、
共享 R8/16 全局 N3和逐请求 N3。保持相同输入、精度、输出预算和计时次数。
暂不跳过 coda block 或采用上一轮未带来收益的选择性词表投影，先隔离缓存语义及预算共享。
