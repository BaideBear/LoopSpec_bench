# 保持候选语义的执行优化复测

10 个臂全部完成，逐 token 匹配同卡 SGLang AR，无 OOM。仍为固定手写开发批，B64、每请求
128 token、每臂一次。生产提交 `048c76c6432ba3f0da152c028903eaecff560f4a`。
不是 mixed64，不宣称已达到 SOTA。

| 策略 | Ouro-1.4B | Huginn-3.5B |
|---|---:|---:|
| 同轮强对照 | LoopCache M1 **2.484×** | WaveFront d8 **1.370×** |
| 原 LoopFill N8，共享索引优化后 | 1.672× | 未运行 |
| 全局 N4，draft 触发 suffix | 2.121×（阈值 0.7） | 1.217×（阈值 0.9） |
| 逐请求 N4，阈值 0.7 | **2.182×** | 1.275× |
| 全局 N4，无 suffix，R8 | 不适用 | **1.285×** |

![速度对照](speedup.png)

`summarize.py` 对照上一轮原始收据：相同输入、物理 GPU、模型摘要的对应臂，其前向次数、
计算行数、串行 loop steps 全部相同；Forest 的来源记账和配额轨迹也完全相同。
这证明该开发批没有通过少算候选获得速度，但两轮时间不是交错配对测量，不能把跨轮百分比
当作精确的因果收益。共享 suffix 提供器优化也使原 LoopFill 受益。

全局预算仍未胜过逐请求控制，所有候选都未超过同轮强对照。下一步隔离较深检查点与反馈剪枝：
Ouro 增加 R3，Huginn 在 R8 后增加 R16；比较保留旧路径、清除近零分数、正值置信度门槛，
并保留同门槛逐请求控制。所有中间预测只指导投机，最终输出仍需完整目标验证。

重建：`PYTHONPATH=. python docs/research/global_speculation_forest/experiments/20261203-host-work/summarize.py`。
