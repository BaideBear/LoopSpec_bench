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

## v3完成的有限结果

2026-12-06 12:21:59，北京时间，v3完成一次128-token推理：
2.855515秒，44.825537 token/s，完整输出与同卡共同SGLang AR逐token相同。
初始bank逐元素匹配共同配方，SHA256为
`30ab59d5ea2d466e843dd7784c3e81cb00a9c6b6aeb45d8499d19cf9002afcee`。
外部GPU进程前后快照均为空，峰值分配69,549,146,624 bytes；
无CUDA OOM或容量拒绝。快照不等于持续隔离证明。

原生统计确认 causal-wide 已启用、FINAL-prefix mode=committed，
joint-core CUDA Graph实际launch4次。统计中的`joint_core_checks=0`表示该检查未开启，
其`max_error=0`不能当作已完成张量一致性检查。
模型/图setup成功、CPU mock guard和完整输出匹配的证据分别解释。

同一原B1 slot-00的已归档速度为：AR 12.140、CopyLoop 50.059、
LoopFill 45.715、forest_full 56.146 token/s。MFH兼容变体的44.826作为外部
原生资格点单独保留，不与完整10组B1均值或整套64批混比，也不宣布SOTA。
详见[审计报告](report.html)。

编译来源、固定上游源码、Cython3.1.6生成C++、H800现场编译扩展及build log
另以2,216,618字节包独立保存至n32，读回SHA一致；
Git仅保留约1.4KB的压缩元数据收据，位于 `preparation/group-archives/`。
该来源观察在资格运行之后完成，不伪称为执行前测得的二进制绑定。

## 下一阶段预声明：仅补齐原B1配额

现已通过有限资格，下一阶段复用v3的slot-00，不重新计时；
只新增原冻结64批计划中B1尚余的slot-01至slot-09，共9次native推理。
不扩成每档64次，不另抽输入，不运行新AR，不测试原实现不支持的共享batch。
同GPU0、同初始化bank、同native profile和三项显式兼容设置、同128输出；
新进程仅做一次排除的warmup4。每个完成组立即单独封存、独立备份并发布。
任何失败保留原始阶段和信号，不补0×、不重跑已完成组。

slot-00与后续9组的profile、generation options、bank摘要、源码和物理GPU
逐项核对；跨进程carry明确披露，不择优挑点。完成后按总token/总时长
汇总这10个B1组，仍作为外部native单请求面板，不能称共享batch全64结果。

## 原B1十组配额已执行完成

2026-12-06 12:39（北京时间），slot-01至09全部完成一次计时，
与carry的slot-00组成原冻结B1的10组。每组128输出，warmup4和模型/图加载排除；
没有重跑AR、重抽输入或择优重测。9个新组均已独立上传n32并读回SHA，
线上main逐组发布。GPU0工作进程已经退出，未启动占卡进程。

按总输出token除以总墙钟，原生MFH兼容变体观测49.465432 token/s；
同10组共同AR为12.124290，CopyLoop为51.962946，LoopFill为44.843262，
含shared-coda的forest_full为56.604608 token/s。
后四项直接复用已封存结果，无本轮新AR计时。

5组完整输出匹配；5组未分类token差异，slot03/05/06/08/09首次不同的
0基输出位置分别为1/58/17/1/11。所有组均生成128token、无OOM或运行失败，
外部GPU进程前后快照为空。首token均相同，不足以证明后续差异来自kernel精度；
共同初始化bank和固定作者源码也不证明每次状态/KV行为相同。
目前49.465432仅作含差异的观测吞吐，不能标成正确性通过或稳健SOTA。
详见[完整B1审计与图表](b1-completion/report.html)。
