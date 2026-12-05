# Huginn等行为选择器：净收益检查

原independent B64 slot0，一组五臂全部匹配共同SGLang AR，无OOM、中断或重跑。同轮local reference/direct的实际工作、生成、读出和决策计数相同；direct local/global分别匹配归档相同语义策略的实际工作。reference逐请求分组也已优化，未让direct独占消除全批重复扫描的机会。

| Arm | token/s | / AR | / full | / direct local | Rows | Core calls | Selection seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ar | 262.863 | 1.000× | 1.0000× | 1.0000× | 260096 | 4064 | 0.0000 |
| shared_full | 394.253 | 1.500× | 1.0000× | 0.9825× | 291896 | 1384 | 0.0000 |
| shared_path_local_reference | 389.736 | 1.483× | 0.9885× | 0.9713× | 278448 | 1408 | 0.7419 |
| shared_path_local_direct | 401.257 | 1.526× | 1.0178× | 1.0000× | 278448 | 1408 | 0.1236 |
| shared_path_global_direct | 390.370 | 1.485× | 0.9902× | 0.9729× | 274992 | 1416 | 0.1073 |

local direct/reference为1.0296，local direct/full为1.0178，global direct/full为0.9902。至少一个direct实现单遍超过full；小幅差异仍不建立稳健性或跨请求独立贡献。实际时间包含选择成本；没有从墙钟扣除计数来推算所谓优化后吞吐。这是已知开发组、固定臂顺序、warmup4、一次计时，主指标包含prefill；decode另存CSV。本轮未重测外部算法，不拼接旧面板最快点，不宣称新SOTA。

[预声明](README.md) · [CSV](metrics.csv) · [审计](audit.json) · [持久GET收据](terminal-backup.json)
