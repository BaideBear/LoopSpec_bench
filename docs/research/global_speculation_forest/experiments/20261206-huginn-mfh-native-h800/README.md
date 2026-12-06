# H800 原生 MFH/LoopAhead：显式 profile 兼容变体

补齐强相关工作资格，保持既有固定64主矩阵与计时不变。
不是新的共享batch实现，也不将外部并发/MPS副本数算成batch size。

## 为何需要新资格组

旧A800组的封存收据已经包含实际GPU结果：
模型和原生图加载完成，但在warmup4的executor构造时失败，
错误为 `computed q1 reuse requires greedy trees and existing ordinary q1 readouts`。
没有完成warmup、没有正式计时、没有输出正确性结论，且不是CUDA OOM。
旧README中“尚无GPU结果”已经过时，旧失败档案继续保留。

固定上游 `d0b01f7386d3b1856845f5ab41798783db2c27cf` 的paper profile
启用 `LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS=available`，但未启用executor要求的
ordinary Q1 top-k，也没有设置包含q1的update levels。
严格配置检查应在加载模型前报告冲突。

v1明确增加一个兼容设置：
`LOOPAHEAD_LOOPAHEAD_ORDINARY_Q1_TOPK=1`。
保留computed reuse、FINAL-prefix机制、作者树参数、graph执行和其余profile环境；
上游212个文件逐一SHA验证，不修改作者源码。
这是满足公开executor前置条件的兼容变体，
**不能称为完全原样的作者配置或直接复现论文加速比**。
设置前后及理由写入每次绑定；不默认改变旧资格脚本。

v1实际通过模型/图与初始bank检查，随后在warmup4前发现第二项缺口：
profile开启Raven causal-wide，而公开runner参数缺少
`draft_raven_parallel_tree=True`，只捕获了staged reference图。
v1没有完成warmup和计时，原失败保存于根目录 `group-archives/`。

v2增加这个显式runner设置，保留而非关闭profile要求的并行树。
先在独立CPU子进程执行原生 `LoopAheadExecutor.__init__` 的真实请求前检查，
用明确的预期graph能力代替实际GPU图，在 `RecurrentRequest` 边界停止。
该检查仅验证参数组合，不证明真实图已捕获；GPU加载后还要检查
`raven_q1_tree_parallel` 实际值。完整CPU结果随该组归档。

v2的CPU请求前检查通过，但在真实parallel-tree图捕获阶段发现第三项
公开profile依赖：joint Q1 core要求per-node DECODE attention，profile没有
`LOOPAHEAD_TREE_DECODE_ATTENTION=1`。错误为
`joint core requires raven TP1/page1/per-node DECODE`，
发生于模型/图加载，warmup和计时均未开始，原始失败单独保留。

v3明确补齐该环境项；新增CPU检查直接执行固定上游
`RavenJointCoreGraphs.__init__` 的三个配置前置guard，
验证原配置拒绝、补齐后通过。它仍不替代GPU图捕获和输出检查。
三项兼容设置均逐项记录，不关闭computed reuse、causal-wide或joint core来绕过错误。

## 冻结合同

- H800 GPU0，与已归档独立B1 slot-00的共同SGLang AR物理UUID相同；
  直接复用该AR完整sealed输出，不重跑AR，不运行HF。
- 原冻结输入与顺序，输出128，ignore EOS，warmup4在计时外，
  native方法只计时一次。作者树内部warmup32保留，不与warmup4混淆。
- T32、context2048、seed20261125；图捕获前绑定共同target的device-FP32初始化bank，
  与独立重建bank逐元素比较，记录摘要。
- 保留作者0.82内存比例，主矩阵0.94；外部native资格速度单独解读。
- 保存effective环境、profile/override、原生统计、输出IDs、输入、
  权重manifest、初始bank、峰值内存、外部GPU进程观测与所有失败原始信号。
- 输出不匹配先标为未分类，不能自动归为kernel误差；不自动重跑。
- 扩展只传源码并在H800编译，环境和权重不经本机中转。

所有终态逐组上传独立n32并读回SHA核验，发布GitHub main。
