# Coda上下文单独贡献：固定64单因素对照

本实验响应“coda前缀共享改变轨迹，贡献应独立列出”。算法候选参数固定，不做参数搜索。
只比较coda separate/shared；调度、逐请求预算、候选容量、metadata执行、
共同arena、T32和位置初始化bank相同。共享会改变浅层条件上下文，不能称为纯执行优化。

沿用原independent跨batch固定64批执行：B1/2/4/8/16/32/64组数为
10/10/10/10/9/9/6，每组AR/separate/shared各执行一次，128输出/request，
warmup4排除。共同arena为全部原条目及separate的R24银行预留，三臂相同。
本次运行内执行共同SGLang AR；不跑HF AR，不新增成本校准，
不把其他arena或运行的绝对吞吐拼进此消融。正式protected64面板参数不变。

先在同一GPU7跑一次不计时的真实GPU审计：原B8 slot0全部8个请求，
16输出；前两个请求在输出位置1/7/15检查同前缀hidden、injected、
recurrent/coda历史与当前KV、完整target logits，并检查所有完整深度coda读路径的写入深度。
审计使用普通bridge路径以便观察，不能替代metadata/CUDA Graph的逐状态证明。
数值误差记录max/mean absolute error及原始hash；输出匹配不自动证明kernel归因。
按用户允许误差进行探索的约束，结构与输出通过可以继续测速，
但有数值差异时保留未分类标签，不宣称完整状态等价。

CPU准备不使用GPU。队列等待已有正式64面板及原生MFH资格检查退出，
再在同一GPU7上顺序执行：target audit、B64、B32、B16、B8、B4、B2、B1。
不修改已有运行队列，不抢第二张卡，不重复已存在尝试，不启动虚假占卡进程。
OOM/KV拒绝/进程信号保留原始日志，失败档不换小batch或记0倍。

每完成一组，已有归档器上传、下载回验SHA；线上publisher提交到main。
CPU准备包包含源码bundle和输入资格收据并单独持久化。
诊断组、测速组和失败证据分开计数，不能将诊断称作第65次速度采样。
实例截止为2026-12-06 14:35:04 +08:00，截止后不启动新任务。
