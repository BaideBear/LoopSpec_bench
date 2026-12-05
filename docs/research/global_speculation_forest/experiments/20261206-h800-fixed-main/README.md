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
独立面板的跨 batch 配额为 10/10/10/10/9/9/6；
历史面板为 10/9/9/9/9/9/9，各自合计 64 次批推理。
九个方法使用同卡、同输入、全深度 SGLang AR，warmup4 不计时。

新深度 2 是原面板的明确扩展，不冒充原论文报告过的配置。
WaveFront、LoopSpec、CopyLoop 的单草稿深度为 2。
LoopCache1 按原策略在 2 到 31 之间动态选择 readout；
LoopCache2/3 使用循环草稿，起始 `draft_depth=2`。循环策略的
`arena.actual_readout_depths` 空数组只表示目标深度预填充元数据，
不表示没有执行浅层计算。
LoopSpec-dual 使用 (2,4)，LoopFill 仍固定 (4,8)/N=16，
PackLoop 的实际浅层执行深度为 2。
PackLoop 不重新校准：保留原深度 4 调度成本与宽度文件，
明确记录其跨深度、跨硬件近似；这些成本不作为 H800 实测耗时。
其他原档位也显式披露 A800→H800 调度成本迁移。

深度 2 的 LoopSpec-dual 理论活跃树上界为每请求 2583 行。
若当前实现的完整 arena 预留已超过物理 GPU 预算，单独记录
`KV_CAPACITY_PRECHECK`，不把该容量预检称为 CUDA OOM。
它反映当前完整预留策略的容量限制，不证明该算法采用其他分配策略也无法执行。
其余方法保持原 batch 执行；不填 0×，不缩小 batch。
实际 CUDA OOM、容量拒绝、进程信号、token 不一致分别保存。

执行入口：`scripts/run_h800_fixed_main.py`。
所有新增文件位于 n33 的 `/data0/gs/LoopSpec_bench_H800_20261205`，
冻结 baseline 和当前推理 checkout 均保持原样；修复与报告在独立工作副本完成。
最多两张空闲 H800，等待期间没有 CUDA context、占卡或空转进程。
每个完成组保存密封 token 见证、输入/源码/设备绑定，
直接上传独立 n32 存储并 GET/SHA 核验，随后通过原发布器提交 main。
输入包按 cell 单独归档，避免在每组中重复调度成本表。

本文是执行协议；只有原始结果与终态审计能证明完成。

当前实际启用的 SGLang 开关与比较范围见
[运行范围说明](RUNTIME_SCOPE.md)。共同 ModelRunner 路径不等于全部
原生服务优化都已启用；该说明不改变主矩阵或新增 GPU 任务。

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
新增组另保留计时前后的外部 GPU 进程见证；方法或对应 AR 任一侧发现
其他进程都会标注风险。两个采样时刻的空列表不能证明整个计时区间无干扰，
缺失见证会单独列出。固定组不因并发风险被静默删除或重新计时。

审计区分“全部请求组已发布”和“全部方法档位成功完成”。容量拒绝属于
已执行但失败的结果；不能据此宣称所有方法成功或研究目标已经达成。
新增 `execution_coverage` 逐档核对全部方法的批次结果：成功、token 漂移、
已分类失败、容量预检以及缺失项分别计数。只有冻结组数齐全、完整结果已归档，
且进程返回码与完整结果的终态一致，才算 `measurements_complete`。
全矩阵的 `all_scheduled_measurements_complete` 表示测速执行完成；
`all_method_tiers_complete` 和原有 `whole_study_complete` 仍严格表示方法全部成功。
这些字段只读取归档，不启动重测，也不将失败或漂移包装成正式速度点。
CopyLoop 成功路径尚未导出逐步截断/接纳上限计数，不能用这些结果推断
其从未截断。PackLoop 成本校验覆盖已准备的调度输入及其绑定，
不声称逐项重新追踪了原校准时的所有原始计时字节。

[工作量诊断](WORK_DIAGNOSTICS.md) 从完整档位的既有计数比较 γ、
循环行和 coda 读出行；它不增加 GPU 测试，也不把计数当成 kernel 耗时。

[Huginn 深度 2 独立面板汇总](HUGINN_D2_INDEPENDENT.md) 已覆盖完整 64 批；
[结构化汇总](huginn-d2-independent-summary.json) 保存七档成功数、原生容量失败、
预检排除、原始吞吐和同组 AR 倍率。该面板完成不代表其余主矩阵或研究目标完成。

[深度 2 历史面板汇总](HUGINN_D2_HISTORICAL.md) 记录另一组完整 64 批，
含七档全部 baseline 的倍率与失败。两个深度 2 面板的 128 批原始结果及终态
均已上线核验；历史面板 B32/B64 的最强完整参考为 AR。其余深度继续按队列测速。

[已完成深度的观测比较](available-depths.html) 将各档完整成功的 D2/D8 参考与 AR
一并纳入选择，并保留组合原型中的 shared coda、设备差异和 B2/B8 外部并发风险。
可用 `python -m scripts.report_h800_available_depths` 从原始归档重新核验和重建，
不启动 GPU 任务。D4 未完成时明确列为待补，不声称全局 SOTA。

2026-12-06 06:35 更新：D4 独立面板 B8/B16/B32/B64 的
10/9/9/6 批全部成功，九个 baseline 与对应 AR 的输出均匹配，
完整结果与进程终态已上线核验。这四档的 D2/D4/D8 面板均已覆盖；
低 batch 的 B1/B2/B4 仍待 D4。
加入 D4 后，四档最强已完成参考依次仍为 D8 CopyLoop、
D8 LoopSpec-dual、D8 LoopSpec-dual 和 D8 LoopSpec，
已有含 shared-coda 组合原型的观测优势依次为 5.10%、3.18%、4.63%、4.00%。
B8 原型与其最强参考来自存在外部并发风险的旧运行，继续保留该标注。
这些是本复现面板内的结果，未扩展为所有原生实现的 SOTA 结论。

后续运行的两项准备与调度修复均保留独立证据：
[Ouro-1.4B 实际文件验收](asset-readiness/ouro-1.4b/README.md)补齐初始迁移未带入的权重与小文件，
只有 CPU 元数据检查，没有提前启动 Ouro GPU 测速；
[CPU 调度接管](recovery-v3/controller-handoff/README.md)解决固定线程对绑定 GPU 的竞争，
保持冻结推理源和已保存计时，恢复最多两张空闲卡上的实际主实验。
