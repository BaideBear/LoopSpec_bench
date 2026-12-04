# 正阈值在线剪枝：独立开发实验排队

源码cf06522。本地干净快照和新集群CPU各34项通过，物理oracle覆盖正阈值逐步/metadata轨迹一致性。
等待进程3045614在算子基线检查3040321结束后申请空闲GPU6；GPU7保持唯一常驻卡。
等待时不持有GPU lease、不创建CUDA模型。正式64组继续使用a6a17a6冻结代码。

四个开发任务：B2/16token短验证，以及B64/B4/B1各128token。
每个任务八臂，预计24个开发测速臂和8个短验证臂，不计入正式64组或已完成开发臂数量。
只比较原在线全局/等分、近零阈值在线全局/等分、AR/优化AR/WFD/LoopFill。
本轮未包含全部九个对手，B1也未包含已知强CopyLoop对照，只能测增量收益，不能验收SOTA。
所有输入为独立Diverse16开发输入，保留同总预算控制。

[冻结开发计划](plan.json) · [排队状态快照](status.json) · [CPU验证](cpu-validation.log) ·
[有限任务driver](driver.py) · [执行等价性与新算法边界](../../positive_confidence_quiet.md)
