# Huginn 原冻结B4 slot0：只改变后缀检索Q

源码3030900，GPU7。六臂一次性完成，完整输出序列逐token匹配同组全深度SGLang AR，无OOM、中断或重测。使用原B4第一组及其原始token；warmup4不计时。它是已观察输入的机制实验，formal_groups=0，不是新64次计划、盲测或完整九组确认。

| 方法 | token/s | core | 实际计算行 |
|---|---:|---:|---:|
| AR | 17.233 | 4064 | 16256 |
| CopyLoop | 64.812 | 760 | 25632 |
| LoopFill N16 | 74.996 | 696 | 34240 |
| 原Forest | 51.473 | 1184 | 18368 |
| Forest N16/Q0 | 52.271 | 1176 | 18848 |
| Forest N16/Q4 | 87.304 | 696 | 32128 |

Q0/Q4具有相同N16、单分支R8/R16/R24及其他参数，只改变suffix_budget。Q4相对Q0高67.0%，相对本轮最强已测对手LoopFill高16.4%。实际后缀执行19072个深度cell，提交9600、丢弃9472、无outstanding；Q0为零。这些是计算单元，不是输出token。收益与减少串行core相符，单次测量不提供方差估计。

原Forest在B4没有开启后缀；直接增加N但仍关闭后缀未解决慢点。下一步预声明[统一低负载N16/Q4、高负载N3/Q0](../../huginn_single_band.md)，先进行原B4九组、全部九个baseline的新对照。该组会在新候选中执行一次，两个候选、两项实验独立统计，不混合速度。

[HTML与图](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [完整精简证据包](terminal-evidence.tar.gz) · [服务器直传回读](terminal-backup.json)。证据包64441bytes，SHA `fa82ab1b7cfe8493b511aeca2b10686e3ff4a0c0032ca9a7156ce963d81a8a8d`。审计重建原冻结输入，核对原B4引用、所有源码hash、配置单因素、全部输出序列、实际计算行和后缀记账。
