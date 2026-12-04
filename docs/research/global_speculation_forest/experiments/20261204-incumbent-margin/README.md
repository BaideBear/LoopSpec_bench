# Ouro精确已有子差值：开发对照

依据[有界代码审查与可证伪假设](../../incumbent_margin_review.md)，在Ouro-1.4B T4/R1/R2/R3上比较原Forest、只gather旧子精确logit差值、精确gather+0.125单检查点hold、LoopCache M1与共享全深度SGLang AR。其他预算、后缀参数、dtype和执行器一致，B32/B64各一次，共10个开发计时臂；输出128，warmup4排除。不改变固定mixed64输入，不重做校准，不计入正式64次覆盖。

56项本地独立暂存快照CPU检查通过，无跳过项；包含真实tiny Ouro与全前缀dense target、真实读出中Top2之外旧子的精确差值，以及旧冻结生产者的禁用兼容轨迹。GPU速度与输出一致性仍待独立测量。

[launch.py](launch.py)在服务器复用现有模型/环境，只同步代码与小证据；先重新运行同56项CPU检查并备份启动证据。[driver.py](driver.py)等待原GPU6独立B64进程结束及该卡空闲，等待期间不持有GPU。之后仅使用GPU6执行有限真实工作，不占第三张卡，不改GPU7正式队列，也不停止任何现有进程。每组每臂只执行一次；终态连同失败信号由服务器直接上传共享存储并GET回读。

本轮使用既有开发输入`validation-prompts-v1.json`，它们此前已被其他候选观测，属于机制迭代，不能称作盲测。只gather控制应与原Forest物理行、提交及丢弃轨迹一致，gap收集成本单独比较；hold必须付清该成本后净提速才继续扩展。已有子缺失或未投入、多个子节点、target阶段均不hold。旧子rank3反例与margin等值边界已覆盖。


准备已完成：源码1725035，驱动PID3276495，根目录`/root/gs/forest-incumbent-margin-1725035`。2026-12-04 18:31北京时间实测该驱动存活、状态为`waiting_existing_actual_work`、未出现在GPU计算进程中；GPU6仍由原B64工作使用，GPU7仍由新候选历史队列使用。该快照不代表新实验已开始GPU测量。

[实际计划](plan.json) · [启动绑定](launch.json) · [本地干净快照56项检查](local-clean-cpu-validation.log) · [远端56项检查](cpu-validation.log) · [未占GPU的等待快照](waiting-snapshot.json) · [精简启动包](launch-evidence.tar.gz) · [共享存储GET回读](launch-backup.json)。启动包4157bytes，SHA `2fbbf84d61427a6392b5159da76e9dcc9dd35863304b34f5012ac0b353c2a991`。


## 终态与判断

2026-12-04 18:39北京时间自然完成，两档共10臂全部逐token匹配共同AR，无OOM；GPU6已释放，没有空转占用。GPU7原正式历史队列继续运行。本实验没有增加正式64次覆盖。

| B | 原Forest | 只gather | gather+hold | M1 | hold事件 |
|---|---:|---:|---:|---:|---:|
| 32 | 456.960 | 506.688 | 515.577 | 506.758 | 8 |
| 64 | 841.240 | 872.520 | 799.078 | 905.596 | 16 |

单位token/s。两档hold相对只gather均没有减少实际行或总core forward。B64为39940行/256 forward，同轮M1为35556行/268 forward：少串行forward仍被额外行和其他成本抵消。B32的单次小幅领先不能作为算法收益证据，尤其只gather与原Forest的工作完全相同但计时已有明显差异；不为此重复跑样本择优。

有资格的精确比较分别3728/7412次。hold的最终target选择：B32旧子2、新子4、未观察2；B64旧子4、新子8、未观察4。未观察是父节点提前被剪除，不当作拒绝或接受。当前门控确实改变了部分提案时机，但未节省总工作，按预设可证伪门槛不扩展正式验收。该结果不支持直接提高margin或把偶然快点当SOTA。

[HTML与批大小图](report.html) · [CSV](metrics.csv) · [事件、源码与工作审计](audit.json) · [完整终态](status.json) · [服务器直传GET回读](terminal-backup.json)。只gather对照包含事件记账，计时差代表新比较路径总成本，不是单独gather kernel时间。后续应先判断是否需要把决策前移并显式限制同时存活的互斥子分支；这是下一项假设，尚未实现或测量。
