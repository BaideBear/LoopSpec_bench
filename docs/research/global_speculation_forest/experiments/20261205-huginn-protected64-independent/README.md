# Huginn独立面板固定64：冻结protected_direct_active64

这是一个完整策略的固定64测试，完整面板尚未完成；已完成档位结果列在文末。
策略在本轮开始前冻结：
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

结果校验的控制器修复：JSON会将冻结样本tuple恢复为list，原控制器直接交给
要求可哈希case的汇总器，会在B64全部推理结束后触发TypeError。
`recompute_summary`只恢复tuple表示并重新验证原收据。
`resume_after.py`等待原控制器3726417自然退出，再调用
`driver_verified_resume.py`校验并复用已完成B64、运行其余档位；
没有完整结果的部分cell拒绝自动重跑。原控制器失败、日志和备份单独保留。
GPU工作仍使用提交`88d3015e9bb858174444a5c767659dae48c266ec`，
推理源码、冻结输入和计时均不修改。回归测试使用经JSON恢复的三个完整slot，
验证旧路径报错、新路径汇总一致且没有再次调用推理。

2026-12-05 19:28（北京时间）：B64六组全部完成，原控制器按预期在汇总边界报
`TypeError: unhashable type: 'list'`；续跑进程3732710验证并复用完整结果，
转入B32。原GPU worker退出码0，没有重复B64计时，失败与handoff哈希一并保留。
完整B64结果：AR246.749、WaveFront340.016、forest_full365.712、
forest358.006 token/s。forest相对最强原参考为1.0529×，相对同语义完整控制
为0.9789×（六组中五组慢于完整控制）。
因此尚未建立新增剪枝的净收益；其余六档尚未完成，不能据此宣布整个64面板胜出。
完整B64封存结果、逐组收据、日志与备份均已保存；最新覆盖以`partial-audit.json`为准。
