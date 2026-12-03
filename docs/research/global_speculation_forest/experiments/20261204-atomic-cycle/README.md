# LoopSpec 单／双草稿的原子周期执行复用

[图表与完整结果](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [直接备份](backup.json)

Huginn B64，同一 A800、同一物理 arena、开发输入 Diverse16 重复组成 64 请求，
每请求 128 token、每臂一次。代码 `effc8f30569f9d82d10cad7bdfe9577497ce13f9`。
本地干净快照 58 项、A800 CPU 62 项检查通过；另有 B2/16-token 十一臂短验证。
11 个测速臂全部匹配同卡共享全深度 AR，无 OOM。

| 方法 | 原路径 token/s | 连续状态 token/s | metadata token/s | metadata 相对原路径 |
|---|---:|---:|---:|---:|
| LoopSpec 单草稿 R8 |355.991|420.081|472.221|+32.65%|
| LoopSpec 双草稿 R8/R16 |351.256|392.103|419.077|+19.31%|

单草稿实际 core 次数始终为 1424，双草稿始终为 1264；各自每请求工作量、输出 hash、
解码 coda/head 行完全一致。metadata staging 分别从 1424→356、1264→316。
原子调度周期 178/158 不变，实际 core 次数没有因调用合并被少计。
CPU 物理 oracle 还核对了逐次 KV 地址、coda 顺序、每次草稿与提交及失败清理。

相同 metadata 执行下，AR 为 287.086、WFD8 为 482.454、全局 R24 Forest 为
515.326、逐请求 R24 Forest 为 499.546 token/s。两种 Forest 相对本轮最强的
WFD8 为 +6.81%/+3.54%，但不能称为全部基线或正式 mixed64 的 SOTA。
本轮未覆盖 CopyLoop/PackLoop 原生链打包的对应复用；也没有修改它们的默认布局。

相较上一轮 R24 B64，全局／逐请求版本的快慢次序反转，双方实际 core 和计算行相同。
代码版本、执行前序不同，不能将跨轮差异唯一归因于 kernel、缓存或时钟，
也不能据此宣称全局分配稳定优于逐请求分配。本轮不改变配置选择规则。
正式候选仍需在固定 mixed64 中与充分优化的强对手同卡比较。

端到端耗时含 prefill；物理 coda/head 计数仅含解码。
备份从服务器直接上传共享存储，115971 字节；整包回读 SHA-256
`62d60c846fb4d4dc79b1e9be5001af699bb24963a79601cedd6caf2efe283d31`。
该有限工作进程退出后再启动其他档位对照，常驻 GPU7 加临时 GPU6，总数不超过两张。
