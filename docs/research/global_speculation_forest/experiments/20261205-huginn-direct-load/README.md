# Direct保护路径的B16/B32负载边界：预声明

B64开发组的local direct曾单遍高于full约1.78%，但尚未验证其他负载。
本轮只检查原independent B16/B32各自slot0，共两组、每组五臂：
AR、shared_full、shared_path_local_reference、shared_path_local_direct、
shared_path_global_direct。每臂每组一次、128输出/request、warmup4；不重复成功计时。

沿用同一个保护路径算法、每请求软预算3、min_active=16，不因batch临时改变参数。
reference也使用一次分组；direct与reference必须有相同实际选择/工作。
每组内使用同GPU7、相同输入token/请求顺序、共同AR和实际slot arena，
metadata与shared-coda语义一致；arena包含separate R24物理bank以沿用既有公共几何。
B16/B32由新显式入口扩展，原六组归因入口的默认范围保持不变。

这是开发边界检查，不是正式64或独立盲测。两组总10臂，不扩成每档64次；
不新增独立校准、不跑HF AR、不重测本轮未包含的外部算法。
所有规划和选择开销在墙钟中，失败保留原始OOM/KV容量/信号，不能记为0×。
只在候选胜过同轮full后讨论正式64；global还必须胜过同样优化的local。
小幅单遍差异不能建立稳定优势。若不同负载需要fallback，先定义并冻结完整规则，
之后用整个固定64计划重新评估，不拼接不同实验的最快点。

只用GPU7一个有限队列，两组结束后退出并清空任务登记。
每个终态及整包直接写持久存储并GET哈希核验，旧实验和冻结输入保持原样。

首次source `18888c3`在B32输入预检中发现旧精简包缺少原收据引用的
`470ba679…fa14`成本文件，未启动driver或GPU计时。
[失败收据](source-setup-failure.json)与[原错误复现日志](setup-preflight-failure.log)保留。
修复使用既有`close_forest_cost_archive`恢复仓库中27621bytes的原字节，
验证SHA与原引用完全一致，原包不覆盖；没有新增校准、借表或成本估计。
这是框架输入闭包的恢复，并非本轮重新测PackLoop。新源码使用独立目录启动。
