# Huginn B64 状态槽位存储对照

源提交 `9dca2f6`，GPU6 `GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d`。
16 条多样开发输入组成 B64，每请求 128 token，各臂计时一次，共用本轮完整 SGLang AR。
七个开发测速臂和四个 B2/16-token 短验证臂均逐 token 匹配 AR，无 OOM 或失败臂。

|方法|原始 views + stack token/s|槽位 gather/scatter token/s|变化|
|---|---:|---:|---:|
|WFD8|356.186|278.962|−21.7%|
|全局 N3 R8/16 共享 coda|327.548|289.438|−11.6%|
|逐请求 N3 R8/16 共享 coda|329.793|288.829|−12.4%|

同轮 AR 为 252.966 token/s。三个开/关对照每请求 loop 步数、计算行、输出 hash 完全一致。
新增状态槽位确实被使用：每臂执行约 85–88 万行 gather/scatter，缓冲区共 284,613,120 字节。
关闭开关后保留缓冲区供后续臂复用，因此部分关闭臂仍记录分配字节，但实际复制行数为零。
没有证据支持此实现提速，不启用默认；未单独量化复制 kernel、索引传输与主机管理各自耗时。

干净快照相关检查 56 通过、2 跳过；远端 14 项 CPU 检查通过。CPU 对照还比较了
Huginn 各次 core 的完整 hidden/injected 输入和 Ouro 的 core 输入，包含剪枝、到达、槽位回收。
Ouro 尚未做该开关的 GPU 速度验证，不能外推本次 Huginn 结论。

133,907 字节精简证据包已直接上传持久存储并整包回读核验，见 `backup.json`。
PID2932352 完成后退出并释放 GPU6；GPU7 的真实 Huginn 服务保留待命。
[HTML 图表](report.html)、[CSV 指标](metrics.csv)由 `summarize.py` 从原始收据审计生成。
该实验没有进入正式 mixed64 验收，也没有达到强基线目标。
