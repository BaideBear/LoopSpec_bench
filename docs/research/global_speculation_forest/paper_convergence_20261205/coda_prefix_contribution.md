# 单列机制：coda 前缀共享及其行为变化

用户在2026-12-05明确要求：将“coda前缀共享”单独列出，因为它影响原AR模型的运行轨迹。
据此，将它从公共执行优化和跨请求调度的收益中分离。论文应分别讨论目标语义、
draft条件上下文和实际执行轨迹，不能用输出相同替代运行轨迹相同。

## 代码实际改变了什么

开关是`ForestConfig.share_readout_cache`，默认`False`。
`Prefill.stored_readout_depths`在启用时只保存T32的prompt coda；
`SGLangHuginnExecutor._prefill_prompt_rows`把该请求R8/R16/R24/T32的
coda路由都映射到完整深度编号的同一个bank。
关闭时，各读出深度使用自己的coda bank。

**这会改变浅层draft读到的前缀KV、候选分布、候选树、接受行为及后续计算轨迹。**
它不是单纯少一次Python调用，也不是可以归入kernel数值漂移的变化。
生成中的当前行仍用其当时循环深度的hidden计算coda并写入路由bank；
不能把共享bank描述为在所有时刻、对所有候选都只包含已提交的T32状态。
端到端影响还包含prompt浅层coda计算/写入的减少，因此单开关的总收益不能全部解释为
更高接受率或KV容量节省。共同arena预分配不变时，逻辑写入减少也不等于实际显存池变小。

原公共AR由无draft的`GreedyPipeline`执行，其prefill只需要T32。
当前代码意图保持完整深度验证读取正确的完整深度祖先，但对这点要分开列证据：

| 问题 | 已有证据 | 证明边界 |
| --- | --- | --- |
| 是否改变draft条件上下文和轨迹 | 真实路由代码；既有shared/separate归因组的工作/generation不同 | 已确认发生变化 |
| 是否篡改公共AR的开关或降低T32 | 当前冻结binding中AR没有该开关；AR策略无draft；目标仍为T32 | 代码/配置证据 |
| full-depth祖先是否被浅层KV污染 | `test_recurrent_forest_shared_coda.py`中的深度oracle覆盖错误草稿、分叉、EOS、同forward祖先、回收与新到达 | CPU物理桥的受控模型证据 |
| 真实Huginn最终输出是否一致 | 已完成GPU收据的输出见证匹配共同SGLang AR | 只覆盖已完成输入，不能推出所有状态/logit相同 |
| 真实GPU同前缀target状态和logit是否等价 | 尚未完成专门逐状态审计 | 保留缺口，不声称已经证明轨迹等价 |

## 对AR轨迹变化的归类与验收

这里必须区分两种轨迹：浅层draft的近似轨迹，以及完整T32目标模型的验证轨迹。
共享已经改变前者；后者是否仍计算同一个目标，需要在**相同已提交token前缀**
下比较，不能拿两棵不同draft树的中间行直接对齐，也不能只看最终argmax。
共享开关不进入公共AR配置，公共AR仍使用独立、无draft的T32执行。

已经排队的真实GPU诊断检查T32 coda每次读取的最后写入者，并在固定见证位置比较
recurrent hidden、injected state、recurrent/post KV历史和当前行，以及完整词表logit。
它是独立、非计时的语义诊断，不能成为速度分母。结果按以下规则归档：

- 发生跨请求、浅层写入覆盖T32祖先或缺失状态：属于状态管理/算法问题，不能解释为kernel精度。
- 状态归属、前缀和初始化相同，但张量数值不同：保存差值和hash，先标记未归类数值差异；
  用户接受一定kernel漂移，不等于已证明这些差异来自kernel。
- 输出匹配且上述检查通过：只支持已测前缀的目标一致性证据，不宣称全状态普遍等价。
- 若最终确认共享改变了目标模型语义，应作为改变目标的独立方法报告，
  其速度不能作为保持原AR目标的无损加速结果。

因此论文单列“coda上下文共享与目标状态隔离”这一机制及其消融；
是否足以构成独立创新点，仍由已有工作核查和正式实验决定。

代码入口：
`bench/recurrent/forest.py`、
`bench/recurrent/runtime.py`、
`bench/recurrent/sglang_huginn.py`；
测试入口：`tests/test_recurrent_forest_shared_coda.py`。

## 已有单独归因结果

复用现有六个已观察slot0开发组的2×2×2归因实验。
下表固定**逐请求分配、metadata执行路径和其余算法参数**，
只比较shared/separate。每臂一次，128输出/request，warmup4排除。
这是六个开发点，不是新增64组结果，没有误差条或显著性结论。

| 工作负载 | B1 | B8 | B64 |
| --- | ---: | ---: | ---: |
| independent：shared / separate吞吐 | 1.0014× | 1.0217× | 1.0444× |
| historical：shared / separate吞吐 | 0.9764× | 0.9611× | 1.0047× |

六对的工作计数均不同，因此不能把这些比值解释为相同计算图的执行优化。
共享并不普遍更快，尤其historical B1/B8观察到退化。
完整global/independent和plain/metadata交叉结果都保留在
[原始因子CSV](../experiments/20261205-huginn-attribution-controls/factor-effects.csv)。

![coda上下文单因素开发组对比](coda-prefix-development.png)

## 论文贡献与图表的拆分

| 层次 | 固定的对照条件 | 可以归因的变化 |
| --- | --- | --- |
| coda上下文机制 | 相同局部分配、预算、执行路径、arena；shared vs separate | draft上下文和计算轨迹改变后的端到端净收益/退化 |
| 执行系统优化 | 固定coda模式和算法决策；plain vs metadata | 同工作执行代价；完整GPU状态轨迹等价仍需对应证据 |
| 循环进度调度 | 固定coda模式、候选驻留和执行路径；full vs stage-budget | 仅新增暂停/推进决策的效果 |
| 跨请求预算 | 固定coda模式、执行路径和预算日程；independent vs global | 跨请求竞争和资源再分配的效果 |

当前protected64面板的`forest`和`forest_full`都启用了shared coda，
因此两者之差可以用于该面板内的执行预算控制，但**不能估计coda共享的独立贡献**。
它们对原基线的总体加速是多个机制的组合效果，不能全部算到跨batch调度。
已冻结的原始结果保留其配置；报告明确标记为“包含shared coda的组合候选”。

下一轮单因素正式消融使用原跨batch固定64次执行清单，B1/2/4/8/16/32/64
组数仍为10/10/10/10/9/9/6。固定相同GPU、T32、初始化bank、输入token、
输出预算、独立分配、metadata路径和共同arena，预声明shared/separate两臂，
保持各臂每组选中执行一次，不新增校准、不挑最快点。
必须先检查真实GPU同前缀的T32 target读写/状态，差异按算法/KV问题与kernel误差分开记录。
同一收据分别统计prefill/decode的coda行与时间、target祖先的实际完成深度、
接受/丢弃量、loop行、core调用和KV峰值；复用运行内计数，不追加独立成本校准。
新64消融的独立执行入口、真实GPU审计钩子和排队合同已实现：
[coda-only fixed64](../experiments/20261205-huginn-coda-only-fixed64/README.md)。
原正式面板与原生MFH资格检查退出后，队列已完成GPU审计及B1–B32共58组测速，
未修改原冻结源码。shared/separate吞吐比按B1/2/4/8/16/32分别为
1.00175/1.02468/1.02067/1.02409/1.02121/1.01810；各档均有计算轨迹变化。
B64在计时前KV容量预检拒绝：需72418114560 bytes，可用72291039994 profiled bytes，
因此缺少该档单因素速度，不计0×、不替换小batch。
GPU审计结构通过、输出匹配，但捕获张量不完全相等，状态为未归类数值差异，
kernel归因和普遍等价均未成立。
这58组以独立报告和逐组收据为准，不能把上面的六个开发点或缺测B64扩称完整64成功。

## 新颖性边界

固定的MFH/LoopAhead公开代码已经包含
`loopahead/engine/q1_final_prefix.py`的只读committed FINAL前缀overlay，
Huginn profile也明确设置`LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX=committed`。
其模式包含完整上下文/绝对位置证明和read bound；
我们的多读出深度路由共享不能直接等同于该实现，但也不能先宣称“首次共享coda前缀”。
当前原生MFH资格检查保留作者该机制和原生图执行路径。

因此先将它单列为**需要独立归因和相关工作核查的算法机制**，
待实际差异与实验支持后，再决定是否能成为独立创新点。
来源见[原论文/代码审计](primary_work_audit.md)和
`third_party/loopahead@d0b01f7386d3b1856845f5ab41798783db2c27cf`。
