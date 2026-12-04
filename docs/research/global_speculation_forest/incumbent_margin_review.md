# 已投入分支的精确差值：有界审查与下一项假设

2026-12-04，gpt-6.2-astra 子Agent（Locke，`01a24081-a726-7361-8179-86f36cca9f48`）完成只读代码审查，已结束。范围限于Ouro的LoopCache M1与Forest改判语义；不是新的三模型交叉审查，也不证明全部论文复现行为。

## 代码结论

LoopCache原仓库b61003f的`loopcache/config.py`在confidence模式默认margin=0.125。`loopcache/batching/dynamic.py`计算真实已有子token的logit与新argmax的logit之差：低于margin时保留已有子链；等于margin允许改判。没有子节点时立即生成，完整target覆盖浅层margin，多个事件取最早cut。本项目适配入口为`bench/recurrent/loopcache.py`。

Forest当前单分支配置只限制本次新增提案数量。`ForestTree._shallow`仍按Top2刷新旧边权；旧子在Top2内时可以与挑战者共同保留。旧子不在Top2时权重可能为零，之后才由共同预算剪枝或完整target重定根丢弃。因此“draft赢家一变就立即删除旧链”是错误描述。

Ouro-1.4B/d1/historical的原固定64次B32/B64中，Forest core forwards为1398、M1为1419，但分别多算6848/13696行。另一开发实验中190次弱改判事件来自窄链，不是上述Forest固定64次，不能据此宣称Forest瓶颈已被因果定位。

## 一个待验证原型

只限Ouro T=4、single分支、R2/R3读出；规划时父节点恰有一个已有子，且该子至少执行过一次loop，才请求已有子token的精确差值。复用`Lane.compare_token`与`Readout.advantage`，同一次词表读出传回Top2与真实旧子gap。

反馈时重新核对该子仍是唯一已有子。若预测不同、精确gap有限且小于0.125，本检查点暂不引入挑战分支，并暂存旧边权/子树；下一读出重新判断。普通容量剪枝仍可删它，没有永久保护额度。完整target不经过此门控，所有提交仍由target确认。

必须用真实旧子的logit，不能用Top1/Top2差值替代。反例：新赢家1.00、第二名0.98、旧子第三名0.75，真实差0.25应允许挑战，错误代理0.02却会保留。还须覆盖等于0.125、弱hold之后target否决、已有子在执行中变化、全局容量剪枝、EOS和因果KV依赖。

## 可证伪实验

先CPU验证，之后一张空闲卡运行有限的独立B32/B64开发对照：原Forest、只精确gather但忽略结果、精确gather+hold、M1以及共同AR。同卡同输入同arena同warmup；不重跑正式64次来搜索阈值。

只gather控制必须与原Forest拥有相同的物理行、提交和丢弃轨迹。记录有资格事件的精确gap区间、旧子排名与投入行数、完整target最终选择、容量/target/结束导致的废弃行、forward数量、实际行数、主机规划和端到端吞吐。若相对只gather不省行或不减串行forward，否定该假设；即使省行，也必须付清gather开销后超过原Forest才扩展。尚无该原型GPU结果，不能据此宣称SOTA。

## 已实现的有界控制

`ForestConfig.incumbent_compare`默认关闭，`incumbent_margin=None`为只gather控制、0.125为hold控制。仅接受T4/R1/R2/R3的有界single配置，不和其他反馈门控混用。复用已有Ouro/SGLang读出中的精确gather，不改kernel、原生基线、dtype或正式队列。

诊断保存实际disagreement事件的父子ID、checkpoint、精确gap、旧子Top2排名（不在Top2时为null）、规划/读出时的已有loop数、是否hold以及该父节点最终完整target选择。父节点被提前剪除则标记不能观察其target；不把此类事件当作接受。只gather的gap分桶参考0.125，纯诊断，不改变候选生成。已投入loop数是观测投入量，不是已证明省下的工作。

CPU验证包含真实tiny Ouro权重与全前缀dense target比较、第三名旧子的精确差值反例、0.125边界、hold过期、容量剪枝、target否决、EOS/连续到达、实际KV依赖与工作守恒，以及禁用时与原冻结生产者逐物理Lane/提交/剪除一致。开发入口为`load_joint16_ouro_incumbent_gather`和`load_joint16_ouro_incumbent_hold0125`，沿用原`load_joint16_ouro`的全局预算与其他参数。GPU实验仍须独立验证，不以CPU正确性代替速度结论。


## 本次GPU证伪结果

[有限B32/B64对照](experiments/20261204-incumbent-margin/report.html)已完成10臂，全部匹配AR。精确比较/hold分别为3728/8与7412/16，hold真实发生，然而两档相对只gather均没有省实际行或core forward。B64 hold为799.078 token/s，同轮M1为905.596。原型未满足预设扩展门槛，不进入正式64次。B32单次515.577略高于M1的506.758，但原Forest与只gather在完全相同工作量下也有较大时间差，不能将该小幅领先归因于hold。

此结果否定本轮“只暂缓一个检查点即可回收足够计算”的收益假设，不否定所有基于分支投入的策略。下一项需要单独论证：提前在互斥分支产生/继续之前作选择，区分省行与增加串行等待的代价；不能直接改大阈值后反复测原样本择优。
