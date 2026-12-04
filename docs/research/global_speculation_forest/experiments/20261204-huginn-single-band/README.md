# Huginn统一负载策略：原B4九组、全九对手确认

## 当前状态：18/64次，B8仍未胜出

B4和B8均已完成原九组，各99计时臂全部匹配共享AR、无OOM或计时重测。B8 Forest **124.816 token/s**，最强CopyLoop **130.738**，仍落后 **4.53%**；LoopFill98.486。两档Forest均为6496个core，B8实际行671360恰为B4两倍。当前候选只完成18/64次、2/7档，其中1档领先；不能宣称全档SOTA。

B8计时完成后，剩余队列因driver漏导入`unseal`而退出，未运行B2；原worker返回0、9组已封存。收尾错误见[原失败状态](remaining-interrupted-terminal.json)、[异常](remaining-interrupted-error.txt)，结果备份见[b8-backup.json](b8-backup.json)。这不是OOM或推理中断，已完成B8不重跑。

鉴于B8仍落后，当前配置不立即扩大到余下46次；先按[宽度过渡方案](../../huginn_width_transition.md)隔离N=8/12/16的作用。GPU6异质输入高batch验证继续。以下原启动及B4段落按到达顺序保留，当时“继续运行”等描述以本段最新终态为准。

**完整B4终态已通过**：原九组99计时臂全部逐token匹配共享SGLang AR，无OOM、中断或重测。Forest **80.014 token/s**，同轮最强CopyLoop **69.424**，领先 **15.25%**；LoopFill为62.825。Forest core6496、实际行335680，CopyLoop core7576、实际行263168。增加有效推测行换取更少串行轮数，本档吞吐获益。实际后缀执行196864个深度cell。

当前本候选仅完成9/64组、1/7档，不宣称全档SOTA或独立面板泛化。后续保持同一候选和b597284源码，在GPU7继续其余55次，顺序B8/B2/B1/B16/B32/B64；不重复已完成B4。每档仍为原九组（B1十组），九个baseline+候选+共享AR，各臂一次。B32保留既有B64成本复用的显式近似，不重新校准。

剩余队列已实际启动：driver PID3235217，`/root/gs/huginn-single-band-remaining-b597284`；启动时GPU6已退出开发任务，GPU7空闲后承接。复用完全相同源码和解释器已通过的12项CPU检查及99臂CUDA证据。[剩余55次绑定](remaining-launch.json) · [B4原依赖](remaining-dependency.json) · [CPU资格复用](remaining-cpu-validation-reuse.json) · [启动包服务器回读](remaining-launch-backup.json)。每档完成立即直传备份，最终再合并终态；B4不用重跑。

[HTML与图](report.html) · [CSV](metrics.csv) · [审计及未测档位](audit.json) · [B4服务器备份GET回读](b4-backup.json)。终态精简包380926bytes，SHA `23fe122de8fe4a222aa4f19a75007c7fb49a02717802c3421e316c539047a994`。以下启动段落保留当时状态，当前以本段完整终态为准。

源码b597284。候选`load_single16_copy8_quiet_metadata`：活跃数≤8使用N16/Q4，其他情况N3/Q0，单分支R8/R16/R24，随真实活跃数切换。它是后缀树检索，不是CopyLoop执行链。参数和执行物理行为见[设计](../../huginn_single_band.md)。

已实际启动GPU7有限工作，driver PID3217836，输出`/root/gs/huginn-single-band-b597284/repo/results/frozen64/historical-d8-b4`。本次复用原固定B4九组的全部ID、顺序及输入token；九个baseline、候选和同组全深度SGLang AR，每臂每组一次，共99计时臂。输出128，warmup4排除，同卡共同arena并统一空闲槽位。没有HF AR或新成本校准。PackLoop沿用原同档成本并声明跨卡UUID差异。

这是观察过的历史输入上的新候选确认，不是盲测。原旧候选64次报告和单组Q0/Q4机制实验独立保存；不会把不同候选的最好档位拼成全64次成绩，也不将机制组重复算作新样本。

启动时新端12项CPU检查通过；原GPU6旧候选队列已自然完成，两张卡的原进程均已退出，启动前再次验证GPU7空闲。本次只使用GPU7，最多1张常驻、2张并发限制不变，没有空转占卡。

此处仅归档启动证据，尚未宣称整档胜出。原B4九组中之前观察过的slot0在本新候选下执行一次，后续完整结果另行收录。[执行绑定](launch.json) · [CPU检查](cpu-validation.log) · [精简启动包](launch-evidence.tar.gz) · [服务器直传GET回读](launch-backup.json)。
