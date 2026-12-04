# Ouro-1.4B / d1 / historical：仅零分暂停的正式 B64 确认

原固定跨 batch 64 次计划中的 B64 九组，全部九个 baseline、候选和同卡 SGLang AR，每臂每组一次。源码 e06d507，统一预热后逻辑槽位顺序；99 个计时臂全部逐 token 匹配，无 OOM、中断或重测。

Forest 1099.018 token/s，最强 LoopCache M1 1207.737，落后 9.00%；相对共享 AR 为 2.080×，未超过最强对照。开发单点领先没有迁移到正式输入，当前不扩大此候选的正式测试。

Forest core 1400 / 实际行 323200；LoopCache M1 core 1419 / 实际行 315520。core 少 19 次，但实际行仍多约 2.43%。暂停 6336 个 node-step，576 次恢复累计保留 512 个 loop；这些计数不等于最终提交收益。只有零分暂停启用，无正分竞争暂停、无输出头门控。

本轮属于已观察 historical 输入上的探索确认，不是盲测。其他 batch 未由此候选覆盖，不能拼接其他候选或旧 noncanonical 结果作为完整曲线。PackLoop 沿用既有成本，跨 GPU UUID 与估计成本限制保留。此轮与 GPU6 的 Huginn B32 任务并行，最多两张 GPU，无其他 GPU7 工作。

完整精简证据已从服务器直传共享存储并 GET 回读验证，SHA 见 terminal-backup.json。HTML、CSV 和审计由 summarize.py 重新打开原冻结输入及绑定生成。

[HTML 与图](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [备份校验](terminal-backup.json)。
