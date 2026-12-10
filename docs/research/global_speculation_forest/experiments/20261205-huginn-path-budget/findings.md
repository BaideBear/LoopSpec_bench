# Huginn保护路径软预算：开发筛选

原independent B64 slot0的一组四臂全部匹配共同SGLang AR，无OOM、中断或重跑。同卡、输入、arena和源码封存通过本地重算；完整执行控制的工作量与原控制相同。输出token/s包含prefill，decode单独保存在CSV，全部选择开销包含在实测时间中。

| Arm | token/s | / AR | / full | / protected local | Rows | Core calls |
| --- | --- | --- | --- | --- | --- | --- |
| ar | 262.610 | 1.000× | 1.0000× | 1.0000× | 260096 | 4064 |
| shared_full | 392.439 | 1.494× | 1.0000× | 1.0070× | 291896 | 1384 |
| shared_path_local3 | 389.707 | 1.484× | 0.9930× | 1.0000× | 278448 | 1408 |
| shared_path_global3 | 386.658 | 1.472× | 0.9853× | 0.9922× | 274992 | 1416 |

保护路径local/full为0.9930，global/full为0.9853，global/local为0.9922。两种保护路径策略都未胜过完整执行，不进入正式64。单遍小差异不建立稳定领先或独立跨batch贡献；本轮未重测外部算法，不宣称新SOTA。这是已知开发组、固定臂顺序、warmup4的结果，不与旧正式均值或旧cap3最快点拼接。

保护的是当前可见最高score路径及合法祖先，软上限允许保护路径超额。真实保护量、超额行、暂停、恢复及规划耗时见CSV；没有校准的价值/时间成本模型。未来target只决定有序提交，未进入在线调度分数。原轨迹的一步hindsight诊断与当前真实执行是两类证据。

[预声明](README.md) · [CSV](metrics.csv) · [审计](audit.json) · [持久GET收据](terminal-backup.json)
