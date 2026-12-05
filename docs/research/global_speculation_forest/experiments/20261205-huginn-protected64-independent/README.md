# Huginn独立面板固定64：冻结protected_direct_active64

这是一个完整策略的固定64测试，尚无性能结论。策略在本轮开始前冻结：
逐请求独立驻留；活跃请求少于64时完整推进；达到64时启用直接读取节点的
最高score连续路径保护，每请求软执行预算3，允许保护路径超额。
保持原候选的N16/N12/N3活跃数规则、R8/16/24读出、metadata和shared-coda语义。

依据是B64开发组min16版本观察+1.78%，B16/B32则为负。
新min64规则会改变B64末段的行为，因此不能继承该开发点的加速比；
本轮从头测试整个规则，不将不同策略的最快点拼接。

输入仍为原frozen64 SHA
`1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc`。
仅Huginn-3.5B、d8、independent面板：
B1/2/4/8/16/32/64的配额10/10/10/10/9/9/6，总计64次批推理，
不是每档64次或64道题；128输出/request，warmup4排除，每臂每组一次。

每组12臂：同卡全深度SGLang AR、原九个baseline（WaveFront、LoopSpec、
双深度LoopSpec、CopyLoop、LoopCache三模式、LoopFill N16、PackLoop）、
相同驻留/生成策略的完整执行控制forest_full、新策略forest。
九个baseline和AR的配置逐字节保持原计划，新增完整执行控制用于隔离新执行选择。
低于阈值时新策略必须与该完整控制有相同实际工作；不声称与旧global驻留候选逐步相同。

使用原完整面板物理arena，所有臂共享，公共0.94内存预算、canonical free slots、
deterministic同seed。这个arena与开发组额外R24 bank的arena不同，因此旧绝对速度不可拼接。
继承并记录PackLoop成本转移的近似，不做独立校准，不跑HF AR。
B32输入闭包只恢复原SHA引用的27621bytes，旧包不覆盖。

执行顺序B64/B32/B16/B8/B4/B2/B1，GPU7单卡有限队列。
若失败，保存原始CUDA OOM、KV容量拒绝、信号或其他阶段；不补0×、不降batch代替，
成功计时不重复。每档终态和整包直传持久存储，GET校验。
每项结果必须匹配共同AR并经原始收据审计；小幅一次计时差异不证明稳定性。
这是已观察开发输入上的确认，不能改称盲测。
