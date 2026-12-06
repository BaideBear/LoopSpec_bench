# 到期前A800无树反馈开发筛选

2026-12-06 13:18确认旧A800仍在线、8卡均空闲。H800 GPU0目前被外部Ray/vLLM使用，
原H800 B64 v1进程继续等待，不改参数、不取消、不将A800结果替代H800数据点。
本轮只使用A800 GPU7，原目录保留，新代码落入独立`~/gs/huginn-sparse-credit-a800-20261206/repo`。
不迁移权重或环境，不启动占卡进程。两集群加起来最多两个真实实验GPU。

原冻结独立B64 slot00，每请求128输出，统一warmup4排除；
按下列固定顺序，每个新arm只计时一次：

1. WaveFront D8：新公共设置下的本轮控制。
2. 无树稀疏反馈链 D8/16/24。
3. 无树硬进度保护链：`child_completed >= target_remaining`时跳过浅层决策。
4. 无树计算信用链：浅层真实winner/child logit gap超过`log1p(c/r)`时替换；
   full target分歧始终覆盖信用。

三个研究候选都无suffix、Top-N树或shared-coda，不声称新颖性已经建立。
推导与未校准概率/成本限制见[局部信用分析](../../paper_convergence_20261205/progress_credit_analysis_20261206.md)。

复用原protected64独立B64同物理GPU7的SGLang AR完整sealed输出，不新增AR或HF AR。
目标T32、context2048、seed20261125、BF16、确定性ordinary DECODE、compact KV、
mem fraction0.94；pinned metadata，quiet window8/metadata bulk。
stored coda depths从原`[4,8,16,32]`改为`[8,16,24,32]`，仍为4个bank；
每种policy只预填自身所需上下文，相关成本完整计入inclusive time。
保留普通词表路径；跳过决策仍需要coda KV写入，不能算作省掉相同行数的GEMM。

输出、首次差异、loop rows/steps、forward、physical coda/vocabulary/requested rows、
替换/保护数、pinned上传、显存峰值和外部进程快照全部保存。
原有AR和旧baseline可作历史参考，但本轮WaveFront才是同设置的新控制；
不能从跨设置比较或一个开发slot宣布SOTA。

每个arm完成立即上传既有独立n32端点、GET/SHA读回，并发布main。
不把私有上传URL写入证据或仓库。失败阶段与原始CUDA OOM/容量/进程信号单独保留。
14:25:04（比14:35:04到期提前10分钟）后禁止启动新arm，给封存留出时间。

## 首轮已完成与后续强控制

首轮四臂均输出完全匹配同卡AR且独立备份。观测token/s：
WaveFront351.834616、稀疏链395.325458、硬保护400.892669、信用链389.218679。
硬保护约比本轮WaveFront快13.94%，但未超过历史同组forest_full402.707309；
信用阈值没有形成净收益，不按解析推导宣布更好。
硬保护跳过7,279个决策，但physical coda/vocabulary仍各34,990行，
印证“跳过决策不等于省掉词表投影”。

## 根据强控制登记的单项后续：提前出生，保持宽度

五项强控制已经结束，正在从独立封存包收齐报告。本轮forest_full观测414.797 token/s，
硬保护400.893，硬保护+selected vocabulary400.035；后者输出与循环工作均不变，
vocabulary行34,990→27,711但没有净墙钟收益。因此不扩大全64的信用阈值或selected-head试验。

仅增加一个预声明的开发arm `huginn_birth_chain_selected`，单独输出`birth/`：
沿单条因果链在D4首次产生后继，D16/D24纠错，仍用硬进度保护和独立coda。
链宽保持最多5个entry，与旧D8链相同，不引入树、suffix或shared-coda。
D4只允许出生，不允许覆写已有后继；全深度T32始终提交并覆盖浅层分歧。
四个bank明确改成`[4,16,24,32]`，不是默认D8标签的等价实现。
记录的`draft_depths`必须报告真实`[4,16,24]`。

假设是更早出生可以减少串行forward，在固定链宽下也可能增加错误行/回滚；
一次B64 slot00只筛选这个成本权衡，不能凭参数变化认定新颖性。
与已完成selected硬保护和selected原型比较；这些参考在更早的进程运行，
bank数量相同但深度不同，完整披露，不重跑已经完成的配置。
每项一次计时、原同卡AR复用、原输入不变、逐项备份与到期截止继续适用。

提前出生实测310.637 token/s，完整输出匹配，loop rows307,388，
core forwards1,584，浅层替换1,960次；旧D8保护链分别为279,920/1,528/1,206。
这个开发输入不支持“更早出生可以减少串行等待”的假设，停止该配置扩展。
十项原始packet合计约1.11MB，报告只存摘要，逐请求/trace继续保留在packet里。

## 单独的coda因素归因，不计作新策略贡献

下一项仅测试`huginn_shared_chain`、`huginn_shared_progress_chain`，顺序固定，
新目录`shared/`。分别与已测独立coda的稀疏链、硬保护链配对；
checkpoint仍为8/16/24，宽度仍为5，原四bank arena不变，
显式将policy的`share_readout_cache`置为True，实际读出映射到target32的位置cache。
两者仍无树、无suffix、无LoopFill候选生成；代码沿用LoopCache的动态单链primitive。

共享会改变浅层coda所见的前缀，不属于算法等价kernel优化。
完整target输出继续逐token与原同卡SGLang AR核对；任何差异先保留原始信号，
不能自动称为精度漂移。本项若提速，首先归入已知shared-coda因素，
不能写成新的跨batch剪枝或计算信用算法贡献。
这项归因用于判断无树路线与原型差距来源，不能替代正式64批竞争力验证。

补充强控制单独保存到`controls/`，不重复原四臂：
固定顺序LoopSpec、LoopSpec-dual、forest_full、forest_full+selected vocabulary、
硬保护链+selected vocabulary，各计时一次。
共同物理GPU、bank、4个coda group、pinned metadata和冻结输入保持相同。
selected只在完成所有coda KV写入后选择需要词表投影的行；
对原组合原型也开放相同优化，不将公共head优化全部归于新算法。
原型的shared-coda、树与suffix能力逐方法显式记录，不能将其混写为无树候选。
新控制执行源与首轮不同，完整配置和原始输出都分别封存。
