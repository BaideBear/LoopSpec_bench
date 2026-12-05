# 执行预算与驻留预算分离：首轮预声明

只测试原independent B64 slot0，共9个计时臂：共同SGLang AR，加separate/shared
两种coda上下文各4臂。每臂一次、128输出/request、warmup4token，不做新校准。
这是开发筛选，不是正式64、不宣称新的SOTA。

每种上下文内保留完全相同的候选生成器、驻留剪枝预算、实际arena和metadata执行路径。
full为已确认的逐请求驻留候选；local3/global3/remaining3仅过滤本轮实际推进的lane，
不因本轮未选中而丢弃hidden/KV。全深度target仍决定有序提交。

| 臂 | 每轮执行上限 | 选择 |
| --- | --- | --- |
| full | 全部保留候选 | 原始控制 |
| local3 | 每请求最多3行，含root | 请求内path-score |
| global3 | 全批最多3×活跃请求行，含每个root | 全局path-score |
| remaining3 | 同global3 | 全局path-score/剩余循环数 |

三种预算臂在active<16时回退原执行路径。选择保持到选中lane的真实读出、
root/frontier变化或未选中依赖阻塞，再重新决策。quiet metadata只能推进到下一次读出前，
并受暂停祖先的已完成深度限制。所有决定和记账开销包含在计时中。

CPU检查覆盖：有暂停/恢复时的全深度AR一致性、依赖合法性、行预算、工作守恒，
plain/quiet逐物理调用一致性，真实Huginn执行器边界（CPU物理桥）的读出/执行一致性，
以及低batch原路径回退。GPU首轮必须全部匹配共同AR；保留失败原始信号，不降batch代替。

若不能胜过同上下文full，不扩大该配置的正式64。若global3/remaining3不能胜过local3，
不把少执行行的收益归因为跨请求联合分配。剩余工作比值只是启发式，未声称概率校准、
完整边际时间成本或已实现论文中的提交价值模型。

执行只使用GPU7，一个有限任务；完成退出，直接持久备份并GET回读。
