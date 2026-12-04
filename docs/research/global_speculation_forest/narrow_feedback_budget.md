# 窄链的 draft 反馈与跨请求执行预算

第一版窄链的 B64 开发测试 core 从268降到260（约3%），但实际行从35556增至38600（约8.6%）；916.421 token/s低于本轮LoopCache934.774和关闭suffix控制970.788。额外后缀前瞻不是免费收益。因此新增共享执行预算，而不是继续无条件推进全部窄链节点。

## 第一版规则

- 仍是每请求一条真实 token 路径，最多使用原 M1 链宽。驻留节点可以暂停，保留原 NodeKey、hidden/KV、loop深度，不增加备选树或额外概率读取。
- 每活跃请求的精确根必进；全局物理执行上限为 `3 × active_requests` 个 cell。3是一个固定对照几何，沿用既有三行研究的候选，不声明为校准最优值。
- 初始检索边权取已有 suffix 经验频率。更深 readout 的 winner 与当前子token一致时，边排名值设为1；轻微改判但 M1 margin保留旧token时，按 `exp(-当前子token的logit差)` 降低排名。没有可用比较logit的新增suffix保持原经验值。它是未校准的排名启发式，1不代表100%接受概率。
- 跨请求按路径排名值选 cell，平分时优先已有loop进度和更近位置。祖先当前所需 KV 必须已经完成，或在同一pass合法推进。最后按原请求/位置顺序执行，保证同深度祖先先于后代写入。
- 等分控制每请求最多3个cell，其他逻辑完全相同。通过 `chain_budget_global3` / `chain_budget_local3` 对照，只有实际出现借用且有净速度收益才能归因于全局分配。
- 全深度提交仍完全由 NarrowSuffixChain 处理。上游 target 改判时删除错误前缀下所有后代，包括已完成 target；未验证token不提交。

## 正确性与证据

检查全局/等分相同总预算、异质边权下真实5/1与3/3配额分配、弱draft翻转改变边排名、非零loop进度暂停恢复、EOS/连续到达、真实CPU tensor/KV对dense target。关闭预算的旧窄链与实际3513024 producer逐物理行、提交、丢弃和诊断回放保持一致。

记录候选行、实际选中行、必进根、暂停node-step、恢复节点及进度、借用pass和限长因果witness。审计要求选中行等于实际executor行、必进根等于请求loop_steps、暂停与执行之和等于候选；每个witness验证父KV就绪。全局分数不是已校准接受概率。

先在相同开发输入上一次对照 AR、LoopCache、LoopFill、关闭suffix、原窄链、等分预算、全局预算；B32/16 token仅短验证，再B64/B1各128 token。每臂一次，同卡同arena。不增加PackLoop校准，不修改原固定64次计划及正在运行的Huginn队列。是否进入正式验收取决于真实净收益，本地干净快照及A800各37项检查通过；原无预算/关闭suffix与3513024的物理轨迹一致。GPU21个计时臂已全部完成并匹配AR，但B64全局838.965低于LC899.787，core增加抵消了行数减少。见experiments/20261204-narrow-feedback-budget/report.html；不扩大此版本正式验收。
