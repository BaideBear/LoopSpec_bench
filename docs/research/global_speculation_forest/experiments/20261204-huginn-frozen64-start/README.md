# Huginn-3.5B / d8 / B64：原冻结九组完整基线确认已启动

源05a08f1，新集群GPU6；原冻结64次跨batch计划中的B64历史九组，全部九个对手、固定Forest及共享SGLang AR。
候选load_joint16_quiet_metadata：R8/R16/R24、全局N3，低活跃数保底与本地复制规则保持原开发配置。
本轮不根据运行结果改参数，不新增校准。共99个计时臂，每臂每组一次；其他batch尚未执行。

实际新端CPU24项通过，已完成模型加载、成本绑定及全部方法的4token预热，并进入首组正式AR计时。
这是启动证据，尚无完整终态速度或SOTA结论。

计时前统一逻辑空闲槽位顺序。compact KV按stored_readout_depths分配，候选R24共享coda历史；
AR/WFD/LoopFill/Forest实际启用metadata quiet，LoopSpec/双草稿/CopyLoop实际启用metadata atomic，
LC三个档位与PackLoop保留原生各自路径。所有方法同物理arena，不运行HF AR。

PackLoop原ragged成本含461个实测点和493个估计点，本轮实际identity差异只有GPU UUID，adapter摘要相同；
保持近似调度成本标记。宽度工件是原正式基线引用的Ouro held-out设备cutoff，不是新Huginn宽度校准。
输入、源码、目标深度、模式和近似范围见binding；启动计划已服务器直传并回读。

进程3151884；目录/root/gs/forest-huginn-frozen64-05a08f1。
终态将独立保存，不覆盖旧基线或原Ouro实验。

[冻结启动命令](launch.json) · [实际绑定](binding.json) · [CPU检查](cpu-validation.log) · [直传回读](launch-backup.json)

12:48实测进度：同一进程已完成模型加载、全部臂预热及首组AR/WFD/LoopSpec/双草稿/CopyLoop计时，正在测LoopCache M1。
这不是首组完整正确性结论或九组终态。物理arena为13760个逻辑槽位、8128行；输入规划KV约40.10GB。
