# 稳定负载整体行预算：开发实验排队

源码0b4ad20，Ouro-1.4B/draft 1。先B2/16token短验证，再B64/B8/B1各128token。
十臂包含共享AR、WaveFront、双草稿LoopSpec、CopyLoop、LoopCache M1、LoopFill N16、
原在线全局/等分，以及新稳态预算全局/等分。每臂一次，预计30个开发测速臂及10个短验证臂。
输入为独立Diverse16，当前尚无该版本GPU结果，不计入正式64组或已完成开发臂。
未包含完整九个基线或PackLoop自适应，仍须后续完整对照才能判断SOTA。

本地23项相关CPU检查通过；A800新快照36项通过，包含前期正阈值/动态分档/输入计划等回归。
初次shared clone因Git alternate链过深而在GPU加载前失败，未影响正式测试、未OOM。
失败目录保留，改为自包含git bundle克隆成功，远端新快照不依赖旧对象链。

等待进程3052293，等待近零阈值任务3045614终态后申请空闲GPU6。
GPU7保持唯一常驻模型，所有等待进程不持有GPU lease或CUDA模型；总卡数不超过两张。
正式a6a17a6固定64组、算子基线、正阈值消融、此项开发实验依次执行。

[固定开发计划](plan.json) · [CPU验证](cpu-validation.log) · [等待快照](status.json) ·
[有限driver](driver.py) · [算法参数与范围](../../steady_load_budget.md)
