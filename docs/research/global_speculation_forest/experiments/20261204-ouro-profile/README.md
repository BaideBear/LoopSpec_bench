# Ouro-1.4B B64：LoopCache M1 与 Forest 的短轨迹

两个方法在GPU6顺序采集各128次core（32–159）；常驻GPU7不执行推理。代码21bfc91，
Diverse16重复四份，输出128token/请求。原始输出均匹配同卡共享AR，所有profile吞吐/加速字段为空。

| 捕获量 | LoopCache M1 | Forest load_joint16 |
|---|---:|---:|
| 实际core行 |26400|29064|
| GPU kernel并集ms |2399.7|2518.8|
| 读出选择GPU kernel ms |8.44|71.07|
| 读出选择NVTX包含ms |152.6|390.0|

读出选择是可优化的候选成本；Forest也执行更多候选行。不能据此断言全部差距由top-k造成，
也不能将这些诊断耗时当作正式速度或直接相减预测收益。两方法捕获forward数相同，但输出进度、
上下文和计算行不同。NVTX包含时间相互嵌套，并含注入/同步开销；GPU归属以CUDA API correlation ID对应的最内层命名scope判定。
`core_pass`残余包含未单列的词表投影等工作；readout_select专指已产出logits之后的选择/置信度路径。

当前候选仍使用完整词表归一化Top-2；下一项可验证假设是融合归一化和Top-2，
保留完整词表分母、target argmax与ties语义，并把同一执行优化开放给所有需要该操作的基线。
尚未实现或测速该kernel，不声称已得到收益。

[分析JSON](analysis.json) · [图表](report.html) · [原始trace直传备份](backup.json)
本目录只存紧凑收据、CSV、分析与图表；两份原始nsys-rep在约5.37MiB服务器归档中，已整包回读核对SHA-256。
不重复把派生SQLite或原始大轨迹加入Git。重建分析可使用早期Huginn报告的analyze.py函数。
