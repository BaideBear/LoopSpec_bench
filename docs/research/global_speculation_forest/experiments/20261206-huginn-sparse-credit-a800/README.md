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
