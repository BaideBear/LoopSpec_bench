# Ouro中间batch：线性执行、窄链与宽树的完整对照

**最新终态（2026-12-05）：**四档全部完成，52个计时臂输出均匹配共同AR；`summarize.py`已独立重算输入、配置、arena、成本来源、KV槽位与输出见证，并核对终态和GET备份收据。linear split在B4/B8/B16/B32分别为129.223/246.236/468.116/925.456 token/s，相对同轮最强PackLoop分别为0.8320/0.8427/0.8683/0.9244倍，四档均未胜出。unit与linear的总工作量相同；仅据此不能证明逐pass完全相同或差距全来自Python。以下启动段落为历史记录。

[完整结果图](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [终态](terminal-matrix.json) · [终态备份](terminal-backup.json)

这是开发筛选，使用原冻结Ouro-1.4B/d1/historical在B32/B16/B8/B4的slot0，四次批推理、52个计时臂，不增加或替代正式64次配额。每档13臂：共同SGLang AR、原九个baseline、unit窄链Forest、线性split实现、N16/Q4宽树。所有方法共享原输入token与顺序、128输出、warmup4排除、同卡同arena，原baseline配置不改。PackLoop使用原EOQ成本与原width工件，没有新校准或HF AR。

问题来自此前单路径实现控制：B64线性split虽比同轮M1快2.37%，却没有覆盖中间档最强PackLoop；B1又落后LoopFill。本项先确认中间档损失来自通用树执行开销，还是窄链本身缺少串行进展。三个候选预先固定，不按本轮输入答案调参，也不把各档最快点拼成统一策略。只有机制成立才预声明下一统一候选，并从原64次条目做完整验证。

有限队列计划在GPU6的Huginn d8独立64次自然退出、服务器终态GET备份核验后接续；等待不创建GPU上下文，GPU7已有d4队列保持原样，总并发最多两卡。运行前四档均做CPU输入和旧成本绑定预检。失败按阶段记录原始CUDA OOM、KV拒绝或进程信号，不以0×或较小batch补点。

[测量入口](../../../../../scripts/run_ouro_mid_controls.py) · [启动器](launcher.py) · [有限驱动](driver.py)。这里只安排依赖齐全的Ouro-1.4B；没有声称Ouro-2.6B已经覆盖。

源码ace6aa7，本地干净快照与A800均通过31项CPU检查。四档原输入、宽树共同arena与PackLoop原成本绑定预检通过；2026-12-04 22:12实测有限驱动PID3355985存活，CPU等待Huginn独立面板PID3316960自然结束，不创建GPU上下文。尚无本实验计时结果；启动与等待记录不代表完成。

[执行绑定](launch.json) · [四档原输入预检](preflight.json) · [A800 CPU检查](cpu-validation.log) · [启动直传备份](launch-backup.json) · [等待快照](after-launch.json)。原始终态、失败信号及最终图表将分别归档。

[终态审计与制图入口](summarize.py)已准备：重新核对原slot0的token与顺序、九基线配置、宽树共同arena、源码SHA、PackLoop原成本绑定和输出hash，逐档保存实际工作量。最强参考同时包含九个baseline与AR；线性和unit的工作量是否相同单独记录，不预设为实现开销收益。当前没有已收取终态，入口只报告缺项，不生成速度图或SOTA结论。
