# 短窗口剖析：恢复收益有限，不能把等待全部归因于主机

GPU7，源码 bf71d30，Ouro-1.4B / d1 / B64 / 128-token 开发输入。LoopCache M1、零缓存、全局缓存顺序各一次，分别捕获第32至159次core共128次。各目标均匹配同过程共享SGLang AR。GPU6原Huginn固定队列继续，无GPU共享或超过两卡。

| 条件 | 实际行 | CUDA kernel总ms | core包含范围ms | shadow prepare ms |
|---|---:|---:|---:|---:|
| LC M1 |26400|2407.093|10575.860|0|
| 零缓存 |26400|2407.068|10065.549|1.648|
| 全局缓存 |26408|2398.367|10233.237|13.470|

这是诊断，全部输出 token/s 和 speedup 字段已置空；不能把 profiler 下耗时作为新速度成绩。kernel和core范围差距含 profiler注入、同步、Python调用、异步调度等影响，不能直接视为可消除的80%主机开销。

NVTX范围存在嵌套。零缓存 shadow_step 包含 loopcache_step，shadow_plan 包含 loopcache_plan；范围不能相加或直接比较成生产开销。固定core窗口也不等于相同提交token窗口：缓存版多8行，不能宣称严格相同工作下的kernel加速。所有arm的topk_rows为0，确实使用cheap argmax/current-child gap路径。

全局缓存选择范围约13.47ms，只解释了被捕获的一项开销，不能单独解释正常测速端到端的全部差距。结合开发整次运行只少0.43%的行、1.12%的core，当前恢复空间有限。下一项研究窄链增加后缀前瞻，先验证同pass多节点target完成后的因果提交；详见 ../../narrow_chain_horizon.md，尚未实现。

第一次诊断输出目录在repo之外，第二次缺少父目录，均在测量前终止；未丢弃这些记录。第三次目录预检修正后完成全部三臂，失败与成功快照分别保存，未覆盖任何测速结果。

完整20,412,416字节原始Nsight/SQLite轨迹由服务器直接上传并GET回读。精简证据包111,611字节也单独直传回读；本地只接收统计CSV、源/输入收据、失败日志和备份证明，没有中转大型轨迹、模型或环境。summarize.py重新验证固定producer源码、目标输出、窗口和CSV聚合。

[HTML 与图](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [精简回读](compact-backup.json) · [完整轨迹回读](terminal-backup.json)。
