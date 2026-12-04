# 延后深层准入的CPU机制控制

这是对“联合草稿窗口能否直接减少串行forward”的最简控制，非真实模型测速：T4/R1、四请求各64输出、无copy、无额外深层反馈，只改变现有PackLoopFixed的cadence。每种前缀函数下独立AR核对全部输出；记录实际forward、计算行和读出批次。

完全正确的浅层预测下，cadence1/2/4/8的core分别66/68/66/66，计算行均1008；并没有因等待而减少core。在两种前缀依赖的错误规则下，cadence8的core增至226/342，相对cadence1的126/162明显增加。这只说明本控制不支持串行减少的解释；不能推断真实拒绝率、GPU时间或其他置信度窗口策略的性能。

本项不占GPU、不进入mixed64、不改变两个Huginn队列。后续如研究验证门控，必须单独衡量读出调用与实际attention打包收益，付清等待和回滚成本，而不是把窗口增大当成收益本身。

[HTML结果表](report.html) · [原始设置与计数](audit.json) · [CSV](metrics.csv)。复现：`PYTHONPATH="$PWD/tests:$PWD" python docs/research/global_speculation_forest/experiments/20261204-window-cadence-cpu/summarize.py`。
