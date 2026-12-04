# Huginn d8/B64：前4/9组不可变进度快照

固定R8/R16/R24全局N3，原冻结九组的完整前四组，非挑选赢家；44个计时臂全部逐token匹配共享AR，无OOM。
按总token/总耗时汇总：候选533.50 token/s，已完成前缀最强对手WaveFront514.29，暂领先3.74%。
尚未完成后五组，也未比较其他草稿，因此不宣称完整cell或SOTA。
这些四组完成于GPU7竞争暂停开发启动之前；后者只与后续slot=6部分阶段重叠。

原始每臂完整token与恢复收据已直接备份共享存储，529996bytes，SHA回读一致。
本目录保留紧凑完整组、绑定、输入/源码核验、CSV、逐组与HTML图；完整九组终态会另存，不改本快照。

[图表](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [原样直传备份](progress-backup.json)。
