# Huginn统一负载策略：原B4九组、全九对手确认

源码b597284。候选`load_single16_copy8_quiet_metadata`：活跃数≤8使用N16/Q4，其他情况N3/Q0，单分支R8/R16/R24，随真实活跃数切换。它是后缀树检索，不是CopyLoop执行链。参数和执行物理行为见[设计](../../huginn_single_band.md)。

已实际启动GPU7有限工作，driver PID3217836，输出`/root/gs/huginn-single-band-b597284/repo/results/frozen64/historical-d8-b4`。本次复用原固定B4九组的全部ID、顺序及输入token；九个baseline、候选和同组全深度SGLang AR，每臂每组一次，共99计时臂。输出128，warmup4排除，同卡共同arena并统一空闲槽位。没有HF AR或新成本校准。PackLoop沿用原同档成本并声明跨卡UUID差异。

这是观察过的历史输入上的新候选确认，不是盲测。原旧候选64次报告和单组Q0/Q4机制实验独立保存；不会把不同候选的最好档位拼成全64次成绩，也不将机制组重复算作新样本。

启动时新端12项CPU检查通过；原GPU6旧候选队列已自然完成，两张卡的原进程均已退出，启动前再次验证GPU7空闲。本次只使用GPU7，最多1张常驻、2张并发限制不变，没有空转占卡。

此处仅归档启动证据，尚未宣称整档胜出。原B4九组中之前观察过的slot0在本新候选下执行一次，后续完整结果另行收录。[执行绑定](launch.json) · [CPU检查](cpu-validation.log) · [精简启动包](launch-evidence.tar.gz) · [服务器直传GET回读](launch-backup.json)。
