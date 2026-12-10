# 保护路径选择器：等行为执行效率资格检查

只测原independent B64 slot0，一组五臂：
AR、shared_full、shared_path_local_reference、shared_path_local_direct、
shared_path_global_direct。每臂一次、128输出/request、warmup4，不做新校准。
已知开发组，不是盲测或正式64；全部成本计入实测。

本轮不改变保护路径算法。reference仍按当前快照选择，
但逐请求参考也使用一次分组，消除反复全批扫描的实现劣势。
direct直接读取实际节点：保护路径已占满软预算时不遍历旁支分数；
有剩余预算时按与`_walk`相同的根到节点乘法顺序求score。
依赖合法性、分数并列顺序、root进度、epoch、paused hidden/KV和metadata行为相同。
不引入未来target、校准模型或额外独立计时。

资格验证包括200组不规则部分状态树×3档预算×局部/全局差分，
含零score、极小权重、依赖缺失及不齐stage；以及完整解码和Huginn物理桥的
reference/direct、plain/quiet执行轨迹和工作守恒比较。
线上必须复核local reference/direct的实际工作和输出一致，
global direct与归档相同语义global的工作一致。

共同的生成、驻留、coda上下文、同槽位arena、输入顺序与GPU7保持一致；
同轮共同SGLang AR。HF AR不运行，旧实验不覆盖。
如果只减少selector时间却没超过full，不把差值“扣掉”后宣称加速。
若不能胜过full，不进入固定64；global要胜过同样优化的local才讨论跨请求收益。
小幅单次差异不证明稳健性；实验的主要判据是等行为与净收益。

进程有限运行后退出，清空任务登记，直接持久备份并GET回读。
任何失败保存原始OOM/KV容量/进程信号，不降batch代替，不重复成功计时臂。
