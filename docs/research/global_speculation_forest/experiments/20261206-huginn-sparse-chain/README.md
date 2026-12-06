# Huginn：无树稀疏反馈链的预声明

2026-12-06。目标是先验证一个不依赖LoopFill候选树或后缀检索的高batch机制，
并不预先声称其新颖性或SOTA。基础推进来自已有LoopCache动态线性链原语；
稀疏checkpoint与已投资计算保护是本轮显式研究变量。

两个候选均为Huginn T32/D8、最多5个活跃链节点、仅argmax反馈：

- `huginn_sparse_chain`：在8/16/24循环读出，预测改变即替换其后整段候选。
- `huginn_progress_chain`：相同checkpoint，但已有子节点完成循环数大于等于
  `32 - 父节点当前checkpoint`时，跳过这一次浅层读出，保留已投资状态；
  所有32循环target读出仍执行，target不匹配始终回滚。

这是减少浅层干预的可证伪规则，不把已完成循环数当成置信度或接受概率。
没有树、suffix、Top-N、跨请求置信度排名、target提前提交或shared-coda。
若它有收益，仍要进一步证明何时成立以及与已有线性投机/深度反馈方法的区别。

## 首轮只测试一个冻结开发组

原64次混合batch计划中的独立B64 slot00，每请求输出128，统一warmup4排除。
两个候选各计时一次，不扩成每档64次、不新抽样、不新增AR或成本校准。
使用同物理H800 GPU0；直接复用已归档pinned metadata开发组的SGLang AR完整输出，
以及WaveFront/forest_full控制的速度。复用是跨进程、跨时间比较，单次差异不能证明稳健增益。

使用确定性SGLang ordinary DECODE、compact KV、pinned metadata，quiet window8/
metadata bulk。两候选都使用独立coda bank；不使用原生MFH的profile或算法。
浅层checkpoint需要D24，因此将控制arena的stored readout depths
`[4,8,16,32]`显式改为`[8,16,24,32]`；仍为4个coda bank，target32保留，
模型、总depth、初始化、容量及请求输入不变。
这不是“相同工作”或“只改kernel”的对照，新增checkpoint的prefill和读出开销计入墙钟。

这里“跳过读出”仅指跳过policy的浅层决策。Huginn coda带有attention，
后续位置仍需要该checkpoint的历史KV，因此统一executor仍执行其coda写入。
本轮保持原控制的普通logits路径，未启用selective vocabulary head；
不能把suppressed计数解释为已省去相同数量的coda或词表GEMM。
CPU测试调用真实SGLangHuginnExecutor路由与显式KV oracle，
确认D24写入仍发生、物理coda/vocabulary行数相同且大于请求决策行数。
该证据证明路由合同，不替代实际GPU数值或性能验证。

记录完整输出、首次不同位置、吞吐、loop steps/rows、forward次数、
目标/浅层读出、被跳过读出、替换数、pinned上传、峰值显存及外部进程快照。
发生数值差异时先标为未分类；没有依据不得自动归为kernel精度。
任何CUDA OOM、KV拒绝、进程信号和失败阶段单独记录，不用0×或缩小batch代替。

每个候选终态立即从H800上传独立n32、GET读回SHA，并逐组发布GitHub main。
不启动占卡进程，不扩展Ouro搜索；若本轮两个候选都无净收益，先保留负结果再迭代机制。

## 已核验的执行准备

两候选与Runtime定向测试共26项通过，包含真实Huginn执行路由的coda写入检查。
扩展到旧Huginn路由套件后共37项：34通过、2跳过、1个已有错误。
该错误调用旧的LoopSpec-dual T32/q1=16，导致q2=32不在target之前；
已从本轮之前的`23c4ffd`源码独立复现，`policy_for`的AST逐项未变。
本轮显式T32/D8不使用这个组合，没有为让套件全绿而修改baseline行为。
记录见[cpu-validation.json](cpu-validation.json)。

执行源`11ccb4f8b84399403f56f380cf8bac7f5ede220b`已部署并启动等待进程。
最近一次[进程/GPU观测](launch-observation.json)确认其仍活着、处于gpu_admission，
没有出现在GPU计算进程列表中；GPU0当前由外部Ray/vLLM工作使用。
最多等待1800秒，空闲后才加载模型；超时原样记录，不挤占或终止外部任务。
当前没有新的GPU性能结论，后续[结果页](report.html)只纳入线上归档的实测包。
