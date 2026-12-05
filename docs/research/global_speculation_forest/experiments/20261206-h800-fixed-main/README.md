# H800 固定批主实验补齐

用户最终范围：仅固定批主实验。优先新增 Huginn-3.5B 单草稿深度 2，
随后 Huginn 深度 4、8；Ouro 仅 1.4B 深度 1。
各配置覆盖历史与独立面板、B=1/2/4/8/16/32/64。
不运行 LoopFill N 消融、SpecBench 连续负载、单请求补充负载、
PackLoop 持续并发或算子探索。

Huginn 深度 8 独立面板已经完成 64 批，其原始归档与独立审计保留复用；
B2/B8 的外部 GPU 干扰风险继续标出。
新增七个面板，各 64 批，共 448 批；每方法每组计时一次，
128 输出 token，请求顺序与输入 token 沿用原冻结计划。
每个面板的跨 batch 配额仍为 10/10/10/10/9/9/6。
九个方法使用同卡、同输入、全深度 SGLang AR，warmup4 不计时。

新深度 2 是原面板的明确扩展，不冒充原论文报告过的配置。
WaveFront、LoopSpec、CopyLoop、LoopCache 的单草稿深度为 2；
LoopSpec-dual 使用 (2,4)，LoopFill 仍固定 (4,8)/N=16，
PackLoop 的实际浅层执行深度为 2。
PackLoop 不重新校准：保留原深度 4 调度成本与宽度文件，
明确记录其跨深度、跨硬件近似；这些成本不作为 H800 实测耗时。
其他原档位也显式披露 A800→H800 调度成本迁移。

深度 2 的 LoopSpec-dual 理论活跃树上界为每请求 2583 行。
若其 KV 下界已超过物理 GPU 预算，单独记录
`KV_CAPACITY_PRECHECK`，不把该容量预检称为 CUDA OOM。
其余方法保持原 batch 执行；不填 0×，不缩小 batch。
实际 CUDA OOM、容量拒绝、进程信号、token 不一致分别保存。

执行入口：`scripts/run_h800_fixed_main.py`。
所有新增文件位于 n33 的 `/data0/gs/LoopSpec_bench_H800_20261205`，
冻结 baseline checkout 保持原样；仅更新 research checkout。
最多两张空闲 H800，等待期间没有 CUDA context、占卡或空转进程。
每个完成组保存密封 token 见证、输入/源码/设备绑定，
直接上传独立 n32 存储并 GET/SHA 核验，随后通过原发布器提交 main。
输入包按 cell 单独归档，避免在每组中重复调度成本表。

本文是执行协议；只有原始结果与终态审计能证明完成。

首次启动的序列化路径错误发生在模型加载前，计时数为零，原日志保留。
修正后，深度 2 的 CopyLoop 真实推理触发原生 80 行接纳上限：
`RuntimeError: no room for mandatory CopyLoop draft row`。
已核对固定上游 `chain_pipeline.py`/`buckets.py` 具有同一拒绝规则，
因此不提高上限或改变算法来掩盖失败。它单独归类为原生前沿容量拒绝，
不称为 CUDA OOM。

后续调度在单方法遇到明确容量失败时继续其余方法；
失败方法没有 0×，部分成功不能输出完整面板加速比。
恢复只在相同物理 GPU、输入、模型、精度、计算源码与 KV 几何下
携带已有成功计时及已分类的失败尝试，保留原始密封文件和执行源，
不重复这些计时。新的恢复脚本与原工作 checkout 隔离，正在进行的原任务
保留原源码和已保存数据。

当前主实验使用独立发布配置
`configs/forest_h800_fixed_main_archive_20261206.json`。
Watch 发布按完整测量组优先，其依赖输入包先于对应组提交；
每轮最多处理四份收据再刷新目录，无测量待发布时每轮至多预发一个输入包。
健康状态分别记录 `published_receipts` 和 `published_timing_groups`，
输入包、终态包数量不作为完成推理组数。
原全局发布器继续处理历史面板及失败尝试，避免两个发布器重复调度当前主实验。

交互报告见 [report.html](report.html)，逐组核验快照见 [audit.json](audit.json)。
运行 `python -m scripts.report_h800_fixed_main` 可从已经发布到 Git 的证据重建报告。
核验包含原冻结 token/批顺序、原始算法配置来源、PackLoop 成本迁移、
实际计算文件的提交哈希、同卡 AR 输出，以及复用计时的原始密封文件。
原始复用绑定压缩为约 62 KB 的独立包，已通过 n32 PUT/GET 回读；
它与现有的逐组归档共同证明复用没有改写原计时或更换物理 GPU。

报告默认仅将完整档位画成正式点。临时结果需要手动开启，
倍率分母只取该方法实际完成的同一组 AR；失败或漂移不冒充完整档位。
深度 8 独立面板保留组合原型及其 shared coda 归因说明。
