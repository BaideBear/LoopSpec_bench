# Lane 构建优化：端到端负面结果

源版本 `50dc98d`，三模型 B64、128 token，12 个开发臂全部匹配同卡 AR。
优化前后的实际执行行数、串行步数、前向次数、工作守恒和完整剪枝轨迹完全一致。
没有测速 OOM。各臂仅测一次，不进行追求有利结果的重复测速。

| 模型 | 同轮强对照 / AR | 原 Forest / AR | fast-plan / AR |
|---|---:|---:|---:|
| Ouro-1.4B | LoopCache M1 2.540× | 2.358× | 2.226× |
| Ouro-2.6B | LoopCache M1 2.815× | 2.709× | 2.606× |
| Huginn-3.5B | WaveFront d8 1.414× | 1.376× | 1.362× |

本轮没有得到端到端改善，开关继续保持默认关闭。该结果不能说明 Python 少做的操作会使
GPU 算法必然变慢；单次计时包含运行状态变化。但它足以阻止把此优化宣传为加速或默认启用。
下一步用短诊断轨迹定位模型、读出和调度开销，不把 profiler 计时作为速度成绩。

重建：`PYTHONPATH=. python docs/research/global_speculation_forest/experiments/20261203-flat-plan/summarize.py`。
