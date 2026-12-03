# Huginn B64 共享 coda 缓存开发对照

源提交 `03f5c86`，GPU6 `GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d`。
同一进程和模型、16 个多样开发输入循环组成 B64，每请求 128 输出 token，每臂计时一次。
所有方法共享该卡这一轮完整 SGLang AR；不与其他轮次拼接比较。
`000.json.gz` 为 B2/16-token 四臂短验证；`001.json.gz` 为八臂正式开发测速，均逐 token 匹配 AR。
这些开发输入没有进入固定 mixed64 验收，不构成 SOTA 结果。

|方法|输出 token/s|× AR|
|---|---:|---:|
|AR|252.889|1.000|
|WFD8|361.082|1.428|
|N4 R8 独立 coda|325.063|1.285|
|N4 R8 共享 coda|331.995|1.313|
|N4 R8/16 独立 coda|324.443|1.283|
|N4 R8/16 共享 coda|330.695|1.308|
|全局 N3 R8/16 共享 coda|330.745|1.308|
|逐请求 N3 R8/16 共享 coda|334.021|1.321|

共享 coda 让两个匹配的 N4 控制分别提高约 2.1%/1.9%，但单次计时的小差距不代表稳定领先。
最好 Forest 仍比 WFD8 低约 7.5%；全局 N3 没有优于逐请求 N3。
共享缓存使用未提交前缀最近的 coda 值，改变 draft 上下文和候选，不能归为精度等价的 kernel 优化。
目标输出一致只说明这些已测输入通过，不能替代所有输入下的正确性证明。

没有跳过 coda block，也没有启用选择性词表投影。记录完整物理读出行、循环工作和剪枝轨迹。
本轮无 OOM 或失败臂。临时进程 PID2917146 完成后退出，GPU6 已释放，GPU7 保留真实模型服务。
精简证据包 140,751 字节直接上传集群持久存储并整包回读核对 SHA-256，见 `backup.json`。

[HTML 图表](report.html)、[CSV 指标](metrics.csv)。在仓库根目录运行
`PYTHONPATH="$PWD" python docs/research/global_speculation_forest/experiments/20261204-shared-coda/summarize.py`
可从原始收据重新审计和生成图表。
